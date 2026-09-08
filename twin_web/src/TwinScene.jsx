import React, { useEffect, useRef } from 'react';
import * as THREE from '../../src/vendor/three/three.module.js';
import { OrbitControls } from '../../src/vendor/three/OrbitControls.js';
import { GLTFLoader } from '../../src/vendor/three/GLTFLoader.js';
import { DRACOLoader } from '../../src/vendor/three/DRACOLoader.js';

const assemblyUrl = '/twin-assets/twin_models/die_bonding/poses/step_01_pick_wafer.glb';

const poseDefs = [
  { key: 'pick', label: '吸取晶圆', url: '/twin-assets/twin_models/die_bonding/poses/step_01_pick_wafer.glb' },
  { key: 'lift', label: '抬起', url: '/twin-assets/twin_models/die_bonding/poses/step_02_lift.glb' },
  { key: 'inspect', label: '拍照检测', url: '/twin-assets/twin_models/die_bonding/poses/step_03_photo_inspect.glb' },
  { key: 'good', label: '良品放置', url: '/twin-assets/twin_models/die_bonding/poses/step_04_place_good.glb' },
  { key: 'bad', label: '次品放置', url: '/twin-assets/twin_models/die_bonding/poses/step_05_place_bad.glb' },
];

const nodeAliases = {
  suction: ['吸盘模组-1', '真空吸盘组件 轻型(GXSF-D-d6-10)-1'],
  wafer: ['晶元-1'],
  xSlider: ['模型.136BS.滑座-1', '136BS'],
  zSlider: ['模型.100BS.L100.滑座-1', '100BS.L100', '100BS'],
  rawArea: ['原料区-1'],
  goodArea: ['摆放区-1'],
  badArea: ['废料区-1'],
  camera: ['相机1-1', '镜头-1'],
};

const calibrationLabels = {
  suction: '吸盘模组',
  zSlider: 'Z轴滑座',
  xSlider: 'X轴滑座',
  wafer: '晶元',
  camera: '相机镜头',
  rawArea: '原料区',
  goodArea: '摆放区',
  badArea: '废料区',
};

const motionCandidateDefs = [
  { key: 'suction_module', group: 'head', name: '吸盘模组-1', label: '吸盘模组' },
  { key: 'vacuum_cup', group: 'head', name: '真空吸盘组件 轻型(GXSF-D-d6-10)-1', label: '真空吸盘' },
  { key: 'wafer_1', group: 'head', name: '晶元-1', label: '被吸取晶元' },
  { key: 'z_slide_2', group: 'head', name: '模型.100BS.L100.滑座-2', label: 'Z滑座-2' },
  { key: 'z_slide_1', group: 'head', name: '模型.100BS.L100.滑座-1', label: 'Z滑座-1' },
  { key: 'external_nozzle', group: 'head', name: '外部部件-真空吸盘', label: '外部真空吸盘' },
  { key: 'external_z_slider', group: 'head', name: '外部部件-Z轴导轨滑座', label: '外部Z轴滑座' },
  { key: 'x_slide_136', group: 'xAxis', name: '模型.136BS.滑座-1', label: '136BS滑座' },
  { key: 'part_0318_6', group: 'xAxis', name: '0318.零件.6-1', label: '0318零件6' },
  { key: 'x_axis_module', group: 'xAxis', name: '模型.MT100BS.L10.200.BC.M20B.C4.3D-1', label: 'X轴模组' },
  { key: 'external_x_slider', group: 'xAxis', name: '外部部件-X轴导轨滑座', label: '外部X轴滑座' },
];

const motionProfiles = {
  testLift: [
    { t: 0.0, name: '测试起点', head: [0, 0, 0], xAxis: [0, 0, 0] },
    { t: 0.5, name: 'Y向测试抬起', head: [0, 0.25, 0], xAxis: [0, 0, 0] },
    { t: 1.0, name: 'Y向测试回落', head: [0, 0, 0], xAxis: [0, 0, 0] },
  ],
  pick: [
    { t: 0.0, name: '吸取位', head: [0, 0, 0], xAxis: [0, 0, 0] },
    { t: 0.4, name: '吸盘吸附', head: [0, 0, 0], xAxis: [0, 0, 0] },
    { t: 1.0, name: '真实抬起', head: [0.009911, 0.08, 0], xAxis: [0.0099, 0, 0] },
  ],
  good: [
    { t: 0.0, name: '吸取位', head: [0, 0, 0], xAxis: [0, 0, 0] },
    { t: 0.22, name: '真实抬起', head: [0.009911, 0.08, 0], xAxis: [0.0099, 0, 0] },
    { t: 0.52, name: '移动拍照位', head: [0.199556, 0.08, 0], xAxis: [0.1996, 0, 0] },
    { t: 0.72, name: '拍照检测', head: [0.199556, 0.08, 0], xAxis: [0.1996, 0, 0] },
    { t: 1.0, name: '良品放置', head: [0.341253, 0, 0], xAxis: [0.3413, 0, 0] },
  ],
  bad: [
    { t: 0.0, name: '吸取位', head: [0, 0, 0], xAxis: [0, 0, 0] },
    { t: 0.22, name: '真实抬起', head: [0.009911, 0.08, 0], xAxis: [0.0099, 0, 0] },
    { t: 0.52, name: '移动拍照位', head: [0.199556, 0.08, 0], xAxis: [0.1996, 0, 0] },
    { t: 0.72, name: '拍照检测', head: [0.199556, 0.08, 0], xAxis: [0.1996, 0, 0] },
    { t: 1.0, name: '次品放置', head: [0.613356, 0, 0], xAxis: [0.6134, 0, 0] },
  ],
};

function preserveAndRepairMaterials(root) {
  const materialCache = new Map();
  const repairMaterial = (source) => {
    if (!source) return new THREE.MeshStandardMaterial({ color: 0xb8c0c7, metalness: 0.18, roughness: 0.58 });
    if (materialCache.has(source.uuid)) return materialCache.get(source.uuid);
    const material = source.clone();
    if (material.map) material.map.colorSpace = THREE.SRGBColorSpace;
    if (material.emissiveMap) material.emissiveMap.colorSpace = THREE.SRGBColorSpace;
    if (material.isMeshStandardMaterial || material.isMeshPhysicalMaterial) {
      const sourceMetalness = Number.isFinite(material.metalness) ? material.metalness : 0.15;
      const sourceRoughness = Number.isFinite(material.roughness) ? material.roughness : 0.55;
      const isMetal = sourceMetalness > 0.65;
      // SolidWorks polished metals are too mirror-like without an HDR environment.
      // Keep their authored color while broadening highlights so details remain readable.
      material.metalness = isMetal ? THREE.MathUtils.clamp(sourceMetalness, 0.58, 0.82) : sourceMetalness;
      material.roughness = isMetal
        ? THREE.MathUtils.clamp(sourceRoughness, 0.22, 0.48)
        : THREE.MathUtils.clamp(sourceRoughness, 0.3, 0.82);
      material.envMapIntensity = 0.7;
    }
    if (material.opacity >= 0.995 && !material.alphaMap) {
      material.opacity = 1;
      material.transparent = false;
      material.depthWrite = true;
    }
    material.needsUpdate = true;
    materialCache.set(source.uuid, material);
    return material;
  };

  root.traverse((node) => {
    if (!node.isMesh) return;
    node.frustumCulled = false;
    node.castShadow = true;
    node.receiveShadow = true;
    if (node.geometry && !node.geometry.getAttribute('normal')) node.geometry.computeVertexNormals();
    node.material = Array.isArray(node.material)
      ? node.material.map(repairMaterial)
      : repairMaterial(node.material);
  });
}

function prepareInteractiveMaterials(root) {
  root.traverse((node) => {
    if (!node.isMesh || !node.material) return;
    const materials = Array.isArray(node.material) ? node.material : [node.material];
    const cloned = materials.map((material) => {
      const copy = material.clone();
      copy.userData.baseOpacity = Number.isFinite(copy.opacity) ? copy.opacity : 1;
      copy.userData.baseTransparent = Boolean(copy.transparent);
      copy.userData.baseDepthWrite = copy.depthWrite;
      copy.userData.poseFade = 1;
      copy.userData.viewMode = 'normal';
      return copy;
    });
    node.material = Array.isArray(node.material) ? cloned : cloned[0];
  });
}

function applyMaterialAppearance(material) {
  const baseOpacity = material.userData.baseOpacity ?? 1;
  const poseFade = material.userData.poseFade ?? 1;
  const xray = material.userData.viewMode === 'xray';
  material.opacity = baseOpacity * poseFade * (xray ? 0.22 : 1);
  material.transparent = xray || poseFade < 0.999 || Boolean(material.userData.baseTransparent);
  material.depthWrite = xray || poseFade < 0.999 ? false : material.userData.baseDepthWrite;
  material.needsUpdate = true;
}

function setModelFade(root, value) {
  root.traverse((node) => {
    if (!node.isMesh || !node.material) return;
    const materials = Array.isArray(node.material) ? node.material : [node.material];
    materials.forEach((material) => {
      material.userData.poseFade = value;
      applyMaterialAppearance(material);
    });
  });
}

function setModelDisplayMode(root, mode) {
  root.traverse((node) => {
    if (!node.isMesh || !node.material) return;
    const materials = Array.isArray(node.material) ? node.material : [node.material];
    materials.forEach((material) => {
      material.userData.viewMode = mode;
      applyMaterialAppearance(material);
    });
  });
}

function createDigitalTwinOverlay() {
  const root = new THREE.Group();
  root.name = 'digital_twin_spatial_overlay';
  const detection = new THREE.Group();
  const trajectory = new THREE.Group();
  root.add(detection, trajectory);

  const markerMaterial = new THREE.MeshBasicMaterial({ color: 0x20e6ff, depthTest: false });
  const actual = new THREE.Mesh(new THREE.SphereGeometry(0.12, 20, 14), markerMaterial);
  const target = new THREE.Mesh(
    new THREE.TorusGeometry(0.21, 0.035, 10, 28),
    new THREE.MeshBasicMaterial({ color: 0x2ee59d, depthTest: false }),
  );
  target.rotation.x = Math.PI / 2;
  const compensated = new THREE.Mesh(
    new THREE.SphereGeometry(0.075, 16, 12),
    new THREE.MeshBasicMaterial({ color: 0xf6d85a, depthTest: false }),
  );
  const arrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 0.01, 0xf6d85a, 0.18, 0.1);
  detection.add(actual, target, compensated, arrow);

  const frustum = new THREE.Mesh(
    new THREE.ConeGeometry(1.15, 2.8, 4, 1, true),
    new THREE.MeshBasicMaterial({ color: 0x23d5ff, transparent: true, opacity: 0.09, side: THREE.DoubleSide, depthWrite: false }),
  );
  frustum.position.set(0, 4.8, 0);
  frustum.rotation.y = Math.PI / 4;
  detection.add(frustum);
  const flash = new THREE.PointLight(0xb9f7ff, 0, 7, 2);
  flash.position.set(0, 4.2, 0);
  root.add(flash);

  const trajectoryGeometry = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]);
  const trajectoryLine = new THREE.Line(
    trajectoryGeometry,
    new THREE.LineBasicMaterial({ color: 0x20e6ff, transparent: true, opacity: 0.9, depthTest: false }),
  );
  trajectory.add(trajectoryLine);
  detection.visible = false;
  trajectory.visible = false;

  const state = {
    mode: 'normal',
    current: new THREE.Vector3(0, 3.1, 0),
    desired: new THREE.Vector3(0, 3.1, 0),
    points: [],
    flashRemaining: 0,
    lastProcessStage: '',
  };
  function updateSpatial(spatial = {}, telemetry = {}, processStage = '') {
    const modelPosition = spatial.controller_model_position;
    if (spatial.coordinate_map?.validated && modelPosition) {
      state.desired.set(Number(modelPosition.x) || 0, Number(modelPosition.y) || 0, Number(modelPosition.z) || 0);
    }
    const platform = spatial.platform || {};
    const measured = platform.actual || {};
    const dx = Math.max(-3, Math.min(3, Number(measured.x) || 0));
    const dy = Math.max(-3, Math.min(3, Number(measured.y) || 0));
    const anchor = state.desired;
    target.position.copy(anchor);
    actual.position.set(anchor.x + dx * 0.45, anchor.y, anchor.z - dy * 0.45);
    compensated.position.copy(anchor);
    const vector = target.position.clone().sub(actual.position);
    arrow.position.copy(actual.position);
    arrow.setDirection(vector.lengthSq() > 1e-8 ? vector.clone().normalize() : new THREE.Vector3(1, 0, 0));
    arrow.setLength(Math.max(0.01, vector.length()), 0.18, 0.1);
    const captureStage = processStage === 'FLY_CAPTURE' || processStage === 'MARK_DETECTION';
    const wasCaptureStage = state.lastProcessStage === 'FLY_CAPTURE' || state.lastProcessStage === 'MARK_DETECTION';
    if (captureStage && !wasCaptureStage) state.flashRemaining = 0.18;
    state.lastProcessStage = processStage;
    const actualFeedback = telemetry.actual || {};
    root.userData.actualFeedback = actualFeedback;
  }
  function update(delta) {
    state.current.lerp(state.desired, 1 - Math.exp(-delta * 8));
    if (state.mode === 'trajectory' && (!state.points.length || state.points[state.points.length - 1].distanceTo(state.current) > 0.015)) {
      state.points.push(state.current.clone());
      if (state.points.length > 100) state.points.shift();
      trajectoryLine.geometry.dispose();
      trajectoryLine.geometry = new THREE.BufferGeometry().setFromPoints(state.points.length > 1 ? state.points : [state.current, state.current]);
    }
    state.flashRemaining = Math.max(0, state.flashRemaining - delta);
    flash.intensity = state.flashRemaining > 0 ? 8 * (state.flashRemaining / 0.18) : 0;
  }
  function setMode(mode) {
    state.mode = mode;
    detection.visible = mode === 'detection' || mode === 'trajectory';
    trajectory.visible = mode === 'trajectory';
  }
  return { root, state, setMode, updateSpatial, update };
}

function materialLuminance(material) {
  const source = Array.isArray(material) ? material[0] : material;
  if (!source?.color) return 0.5;
  const color = source.color;
  return color.r * 0.2126 + color.g * 0.7152 + color.b * 0.0722;
}

function addMajorStructureEdges(root) {
  root.updateMatrixWorld(true);
  const assemblySize = new THREE.Vector3();
  getVisibleMeshBox(root).getSize(assemblySize);
  const assemblyMax = Math.max(assemblySize.x, assemblySize.y, assemblySize.z, 0.001);
  const candidates = [];

  root.traverse((node) => {
    if (!node.isMesh || !node.geometry || node.userData?.cadEdges) return;
    const size = new THREE.Vector3();
    new THREE.Box3().setFromObject(node).getSize(size);
    const importance = Math.max(size.x, size.y, size.z) / assemblyMax;
    if (importance >= 0.055) candidates.push({ node, importance });
  });

  candidates
    .sort((left, right) => right.importance - left.importance)
    .slice(0, 30)
    .forEach(({ node }) => {
      const geometry = new THREE.EdgesGeometry(node.geometry, 34);
      const darkPart = materialLuminance(node.material) < 0.16;
      const material = new THREE.LineBasicMaterial({
        color: darkPart ? 0x91a8b2 : 0x25343d,
        transparent: true,
        opacity: darkPart ? 0.3 : 0.42,
        depthTest: true,
        depthWrite: false,
        toneMapped: false,
      });
      const edges = new THREE.LineSegments(geometry, material);
      edges.name = `${node.name || 'part'}_cad_edges`;
      edges.renderOrder = 2;
      edges.userData.cadEdges = true;
      node.add(edges);
    });
}

function getVisibleMeshBox(root) {
  const candidates = [];
  root.updateMatrixWorld(true);
  root.traverse((node) => {
    if (!node.visible || node.userData?.externalPart) return;
    if (!node.isMesh || !node.geometry) return;
    const meshBox = new THREE.Box3().setFromObject(node);
    if (meshBox.isEmpty()) return;
    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    meshBox.getSize(size);
    meshBox.getCenter(center);
    if (Math.max(size.x, size.y, size.z) < 1e-7) return;
    candidates.push({ box: meshBox, center });
  });
  if (!candidates.length) return new THREE.Box3().setFromObject(root);
  if (candidates.length < 8) {
    return candidates.reduce((box, item) => box.union(item.box), new THREE.Box3());
  }
  const median = (values) => {
    const sorted = [...values].sort((left, right) => left - right);
    const middle = Math.floor(sorted.length / 2);
    return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
  };
  const robustCenter = new THREE.Vector3(
    median(candidates.map((item) => item.center.x)),
    median(candidates.map((item) => item.center.y)),
    median(candidates.map((item) => item.center.z)),
  );
  const distances = candidates.map((item) => item.center.distanceTo(robustCenter));
  const distanceLimit = Math.max(0.6, median(distances) * 3.2);
  const core = candidates.filter((item) => item.center.distanceTo(robustCenter) <= distanceLimit);
  const selected = core.length >= Math.max(4, candidates.length * 0.45) ? core : candidates;
  return selected.reduce((box, item) => box.union(item.box), new THREE.Box3());
}

function calculateAssemblyNormalization(root, targetSize = 16) {
  root.updateMatrixWorld(true);
  const box = getVisibleMeshBox(root);
  const center = new THREE.Vector3();
  const size = new THREE.Vector3();
  box.getCenter(center);
  box.getSize(size);
  return {
    center,
    scale: targetSize / Math.max(size.x, size.y, size.z, 0.001),
  };
}

function normalizeAssembly(root, normalization) {
  const wrapper = new THREE.Group();
  wrapper.add(root);
  wrapper.position.copy(normalization.center).multiplyScalar(-1);

  const group = new THREE.Group();
  group.add(wrapper);
  group.scale.setScalar(normalization.scale);
  group.position.set(0, 0, 0);
  group.updateMatrixWorld(true);
  group.userData.modelWrapper = wrapper;
  group.userData.sharedNormalization = normalization;
  return group;
}

function createContactShadowPlane(referenceModel) {
  referenceModel.updateMatrixWorld(true);
  const box = getVisibleMeshBox(referenceModel);
  const size = new THREE.Vector3();
  const center = new THREE.Vector3();
  box.getSize(size);
  box.getCenter(center);
  const geometry = new THREE.PlaneGeometry(Math.max(size.x * 1.22, 4), Math.max(size.z * 1.22, 4));
  const material = new THREE.ShadowMaterial({ color: 0x000000, opacity: 0.3 });
  material.depthWrite = false;
  const plane = new THREE.Mesh(geometry, material);
  plane.name = 'assembly_contact_shadow';
  plane.rotation.x = -Math.PI / 2;
  plane.position.set(center.x, box.min.y - 0.025, center.z);
  plane.receiveShadow = true;
  plane.renderOrder = -1;
  return plane;
}

function loadGltf(loader, url) {
  return new Promise((resolve, reject) => {
    loader.load(url, resolve, undefined, reject);
  });
}

function frameCamera(camera, controls, object) {
  object.updateMatrixWorld(true);
  const box = getVisibleMeshBox(object);
  const center = new THREE.Vector3();
  const size = new THREE.Vector3();
  box.getCenter(center);
  box.getSize(size);

  const maxDim = Math.max(size.x, size.y, size.z, 1);
  const distance = maxDim * 0.3;
  const compositionOffset = new THREE.Vector3(maxDim * 0.075, -maxDim * 0.065, 0);
  camera.position.set(center.x + distance * 0.82, center.y + distance * 0.46, center.z + distance * 0.72).add(compositionOffset);
  camera.near = 0.0001;
  camera.far = Math.max(1000, distance * 60);
  camera.updateProjectionMatrix();
  controls.target.copy(center).add(compositionOffset);
  controls.cursor.copy(controls.target);
  controls.update();
}

function frameOrthographicCamera(camera, controls, object, aspect) {
  object.updateMatrixWorld(true);
  const box = getVisibleMeshBox(object);
  const center = new THREE.Vector3();
  const size = new THREE.Vector3();
  box.getCenter(center);
  box.getSize(size);
  const maxDim = Math.max(size.x, size.y, size.z, 1);
  const halfHeight = maxDim * 0.15;
  camera.left = -halfHeight * aspect;
  camera.right = halfHeight * aspect;
  camera.top = halfHeight;
  camera.bottom = -halfHeight;
  camera.near = 0.01;
  camera.far = maxDim * 100;
  const compositionOffset = new THREE.Vector3(maxDim * 0.075, -maxDim * 0.065, 0);
  camera.position.set(center.x + maxDim * 1.7, center.y + maxDim, center.z + maxDim * 1.5).add(compositionOffset);
  camera.zoom = 1;
  camera.updateProjectionMatrix();
  controls.target.copy(center).add(compositionOffset);
  controls.cursor.copy(controls.target);
  controls.update();
}

function configureSolidWorksLikeControls(controls) {
  controls.enableDamping = true;
  controls.dampingFactor = 0.075;
  controls.enablePan = true;
  controls.enableZoom = true;
  controls.enableRotate = true;
  controls.screenSpacePanning = true;
  controls.zoomToCursor = true;
  controls.rotateSpeed = 0.72;
  controls.panSpeed = 0.95;
  controls.zoomSpeed = 1.2;
  controls.minDistance = 0;
  controls.maxDistance = Infinity;
  controls.minZoom = 0;
  controls.maxZoom = Infinity;
  controls.mouseButtons = {
    LEFT: THREE.MOUSE.ROTATE,
    MIDDLE: THREE.MOUSE.PAN,
    RIGHT: THREE.MOUSE.PAN,
  };
  controls.touches = {
    ONE: THREE.TOUCH.ROTATE,
    TWO: THREE.TOUCH.DOLLY_PAN,
  };
}

function findMotionNodes(root) {
  const nodes = Object.fromEntries(Object.keys(nodeAliases).map((key) => [key, []]));
  root.traverse((node) => {
    if (!node.name) return;
    const normalizedName = node.name.replace(/\s+/g, '').toLowerCase();
    Object.entries(nodeAliases).forEach(([key, aliases]) => {
      const matched = aliases.some((alias) => {
        const normalizedAlias = alias.replace(/\s+/g, '').toLowerCase();
        return node.name === alias || node.name.includes(alias) || normalizedName.includes(normalizedAlias);
      });
      if (matched) {
        nodes[key].push(node);
      }
    });
  });
  return nodes;
}

function collectNamedNodes(root) {
  const namedNodes = [];
  const seen = new Set();
  root.traverse((node) => {
    if (!node.name || seen.has(node.uuid)) return;
    seen.add(node.uuid);
    namedNodes.push({
      uuid: node.uuid,
      name: node.name,
      type: node.type || 'Object3D',
      isMesh: Boolean(node.isMesh),
    });
  });
  return namedNodes.sort((left, right) => left.name.localeCompare(right.name, 'zh-Hans-CN'));
}

function vectorFromArray(value) {
  return new THREE.Vector3(value[0] || 0, value[1] || 0, value[2] || 0);
}

function lerpFrame(frames, progress) {
  const asRuntimeFrame = (frame) => ({
    name: frame.name,
    head: vectorFromArray(frame.head),
    xAxis: vectorFromArray(frame.xAxis),
  });
  if (progress <= 0) return asRuntimeFrame(frames[0]);
  if (progress >= 1) return asRuntimeFrame(frames[frames.length - 1]);
  let from = frames[0];
  let to = frames[frames.length - 1];
  for (let index = 0; index < frames.length - 1; index += 1) {
    if (progress >= frames[index].t && progress <= frames[index + 1].t) {
      from = frames[index];
      to = frames[index + 1];
      break;
    }
  }
  const span = Math.max(0.0001, to.t - from.t);
  const alpha = THREE.MathUtils.smoothstep((progress - from.t) / span, 0, 1);
  const mix = (key) => vectorFromArray(from[key]).lerp(vectorFromArray(to[key]), alpha);
  return {
    name: alpha < 0.5 ? from.name : to.name,
    head: mix('head'),
    xAxis: mix('xAxis'),
  };
}

function findExactNamedNodes(root, names) {
  const result = [];
  const wanted = new Set(names);
  root.traverse((node) => {
    if (wanted.has(node.name)) result.push(node);
  });
  return result;
}

function normalizeNodeName(name) {
  return String(name || '').replace(/\s+/g, '').toLowerCase();
}

function findAllCandidateNodes(root, name) {
  const result = [];
  const wanted = normalizeNodeName(name);
  root.traverse((node) => {
    const current = normalizeNodeName(node.name);
    if (node.name === name || current.includes(wanted) || wanted.includes(current)) {
      result.push(node);
    }
  });
  return result;
}

function createMotionController(root) {
  const nodes = findMotionNodes(root);
  const namedNodes = collectNamedNodes(root);
  const nodesByUuid = new Map();
  root.traverse((node) => {
    nodesByUuid.set(node.uuid, node);
  });
  const candidateNodes = motionCandidateDefs.map((candidate) => ({
    ...candidate,
    nodes: findAllCandidateNodes(root, candidate.name),
    selectedUuid: '',
    enabled: false,
  }));
  const movableGroups = {
    head: candidateNodes
      .filter((candidate) => candidate.group === 'head')
      .flatMap((candidate) => candidate.nodes),
    xAxis: candidateNodes
      .filter((candidate) => candidate.group === 'xAxis')
      .flatMap((candidate) => candidate.nodes),
  };
  const calibrationGroups = {
    suction: nodes.suction,
    zSlider: nodes.zSlider,
    xSlider: nodes.xSlider,
    wafer: nodes.wafer,
    camera: nodes.camera,
    rawArea: nodes.rawArea,
    goodArea: nodes.goodArea,
    badArea: nodes.badArea,
  };
  const initial = new Map();
  [...Object.values(movableGroups).flat(), ...Object.values(calibrationGroups).flat(), ...nodesByUuid.values()].forEach((node) => {
    if (!initial.has(node.uuid)) {
      initial.set(node.uuid, {
        node,
        position: node.position.clone(),
        quaternion: node.quaternion.clone(),
        scale: node.scale.clone(),
      });
    }
  });

  let profile = motionProfiles.pick;
  let playing = false;
  let elapsed = 0;
  let lastStep = '待机';
  let calibration = { group: 'suction', offset: new THREE.Vector3(0, 0, 0) };
  let motionScale = 8;
  const duration = 5.6;

  function applyOffset(groupKey, offset) {
    candidateNodes
      .filter((candidate) => candidate.enabled && candidate.group === groupKey && candidate.nodes.length)
      .forEach((candidate) => {
        candidate.nodes.forEach((node) => {
          const base = initial.get(node.uuid);
          if (base) node.position.copy(base.position).add(offset);
        });
    });
  }

  function motionCandidatesStatus() {
    return candidateNodes.map((candidate) => ({
      key: candidate.key,
      label: candidate.label,
      name: candidate.name,
      group: candidate.group,
      found: candidate.nodes.length > 0,
      count: candidate.nodes.length,
      selectedUuid: candidate.selectedUuid,
      enabled: candidate.enabled,
    }));
  }

  function emitStatus() {
    const missing = Object.entries(nodes)
      .filter(([, value]) => value.length === 0)
      .map(([key]) => key);
    window.dispatchEvent(new CustomEvent('die-motion-status', {
      detail: {
        boundCount: Object.values(nodes).reduce((sum, value) => sum + value.length, 0),
        groupCounts: Object.fromEntries(
          Object.entries(calibrationGroups).map(([key, value]) => [key, value.length]),
        ),
        namedNodes,
        motionCandidates: motionCandidatesStatus(),
        motionScale,
        calibration: {
          group: calibration.group,
          label: calibrationLabels[calibration.group] || calibration.group,
          offset: {
            x: calibration.offset.x,
            y: calibration.offset.y,
            z: calibration.offset.z,
          },
        },
        missing,
        playing,
        step: lastStep,
        time: elapsed,
      },
    }));
  }

  function reset() {
    playing = false;
    elapsed = 0;
    lastStep = '复位';
    initial.forEach((base) => {
      base.node.position.copy(base.position);
      base.node.quaternion.copy(base.quaternion);
      base.node.scale.copy(base.scale);
    });
    emitStatus();
  }

  function setCandidateEnabled(key, enabled) {
    const candidate = candidateNodes.find((item) => item.key === key);
    if (candidate) candidate.enabled = Boolean(enabled);
    playing = false;
    lastStep = `候选节点${enabled ? '启用' : '关闭'}`;
    initial.forEach((base) => {
      base.node.position.copy(base.position);
      base.node.quaternion.copy(base.quaternion);
      base.node.scale.copy(base.scale);
    });
    emitStatus();
  }

  function setCandidateBinding(key, nodeUuid) {
    const candidate = candidateNodes.find((item) => item.key === key);
    if (!candidate) return;
    const node = nodeUuid ? nodesByUuid.get(nodeUuid) : null;
    candidate.selectedUuid = node ? nodeUuid : '';
    candidate.nodes = node ? [node] : findAllCandidateNodes(root, candidate.name);
    if (node) {
      candidateNodes.forEach((item) => {
        item.enabled = item.key === key;
      });
      root.traverse((item) => {
        if (item.userData?.externalPart) item.visible = false;
      });
      let cursor = node;
      while (cursor && cursor !== root) {
        if (cursor.userData?.externalPart) cursor.visible = true;
        cursor = cursor.parent;
      }
      node.traverse?.((child) => {
        child.visible = true;
      });
    }
    playing = false;
    lastStep = node ? `绑定 ${candidate.label}` : `恢复 ${candidate.label}`;
    initial.forEach((base) => {
      base.node.position.copy(base.position);
      base.node.quaternion.copy(base.quaternion);
      base.node.scale.copy(base.scale);
    });
    emitStatus();
  }

  function setMotionScale(value) {
    motionScale = Math.max(0.1, Math.min(80, Number(value) || 1));
    playing = false;
    lastStep = `运动倍率 ${motionScale.toFixed(1)}x`;
    initial.forEach((base) => {
      base.node.position.copy(base.position);
      base.node.quaternion.copy(base.quaternion);
      base.node.scale.copy(base.scale);
    });
    emitStatus();
  }

  function applyCalibration(groupKey, offset, nodeUuid = '') {
    playing = false;
    calibration = { group: groupKey, offset };
    const exactNode = nodeUuid ? nodesByUuid.get(nodeUuid) : null;
    const group = exactNode ? [exactNode] : (calibrationGroups[groupKey] || []);
    lastStep = exactNode ? `校准节点 ${exactNode.name}` : `校准 ${calibrationLabels[groupKey] || groupKey}`;
    group.forEach((node) => {
      const base = initial.get(node.uuid);
      if (base) node.position.copy(base.position).add(offset);
    });
    emitStatus();
  }

  function setProfile(name) {
    reset();
    profile = motionProfiles[name] || motionProfiles.pick;
    elapsed = 0;
    playing = true;
    emitStatus();
  }

  function update(deltaSeconds) {
    if (!playing) return;
    elapsed = Math.min(duration, elapsed + deltaSeconds);
    const frame = lerpFrame(profile, elapsed / duration);
    lastStep = frame.name;
    const xAxisOffset = frame.xAxis.clone().multiplyScalar(motionScale);
    const headOffset = frame.head.clone().multiplyScalar(motionScale);
    applyOffset('xAxis', xAxisOffset);
    applyOffset('head', headOffset);
    if (elapsed >= duration) playing = false;
    emitStatus();
  }

  emitStatus();
  return {
    pause() {
      playing = false;
      emitStatus();
    },
    play() {
      playing = true;
      emitStatus();
    },
    reset,
    applyCalibration,
    setCandidateEnabled,
    setCandidateBinding,
    setMotionScale,
    setProfile,
    update,
  };
}

function createPoseSequenceController(poseModels) {
  let activeKey = 'pick';

  function setVisiblePose(key) {
    const selected = poseModels.find((pose) => pose.key === key);
    if (!selected) return false;
    poseModels.forEach((pose) => {
      pose.model.visible = pose.key === key;
      setModelFade(pose.model, pose.key === key ? 1 : 0);
    });
    activeKey = key;
    return true;
  }

  function currentPose() {
    return poseModels.find((pose) => pose.key === activeKey) || poseModels[0];
  }

  function emitStatus() {
    const pose = currentPose();
    window.dispatchEvent(new CustomEvent('die-motion-status', {
      detail: {
        boundCount: poseModels.length,
        groupCounts: {},
        motionCandidates: [],
        namedNodes: [],
        missing: [],
        playing: false,
        step: pose ? `总装状态：${pose.label}` : '总装状态',
        time: 0,
      },
    }));
  }

  function reset() {
    setVisiblePose('pick');
    emitStatus();
  }

  function setProfile(name) {
    const directPose = {
      pick: 'pick',
      testLift: 'lift',
      good: 'good',
      bad: 'bad',
    }[name];
    if (directPose) showPose(directPose);
  }

  function showPose(key) {
    if (key === activeKey || !setVisiblePose(key)) return;
    emitStatus();
  }

  reset();
  return {
    pause() {
      emitStatus();
    },
    play() {
      emitStatus();
    },
    reset,
    setCandidateEnabled() {},
    setCandidateBinding() {},
    setMotionScale() {},
    applyCalibration() {},
    showPose,
    setProfile,
    update() {},
  };
}

function emitViewerStatus(detail) {
  window.dispatchEvent(new CustomEvent('die-motion-status', {
    detail: {
      boundCount: 0,
      missing: [],
      playing: false,
      step: '加载中',
      time: 0,
      ...detail,
    },
  }));
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return '未知大小';
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(2)} MB`;
}

function setCameraView(camera, controls, object, view) {
  object.updateMatrixWorld(true);
  const box = getVisibleMeshBox(object);
  const center = new THREE.Vector3();
  const size = new THREE.Vector3();
  box.getCenter(center);
  box.getSize(size);
  const maxDim = Math.max(size.x, size.y, size.z, 1);
  const distance = maxDim * 0.3;
  const offsets = {
    front: new THREE.Vector3(0, 0, 1),
    top: new THREE.Vector3(0, 1, 0.001),
    right: new THREE.Vector3(1, 0, 0),
    iso: new THREE.Vector3(0.9, 0.42, 0.78).normalize(),
  };
  const offset = offsets[view] || offsets.iso;
  const compositionOffset = new THREE.Vector3(maxDim * 0.075, -maxDim * 0.065, 0);
  controls.target.copy(center).add(compositionOffset);
  controls.cursor.copy(controls.target);
  camera.position.copy(center).add(offset.multiplyScalar(distance)).add(compositionOffset);
  camera.near = 0.0001;
  camera.far = Math.max(1000, distance * 80);
  camera.updateProjectionMatrix();
  controls.update();
}

export default function TwinScene() {
  const containerRef = useRef(null);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return undefined;

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.2;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.setClearColor(0x02101a, 0);
    container.appendChild(renderer.domElement);
    renderer.domElement.addEventListener('contextmenu', (event) => event.preventDefault());

    const scene = new THREE.Scene();
    const twinOverlay = createDigitalTwinOverlay();
    scene.add(twinOverlay.root);
    const perspectiveCamera = new THREE.PerspectiveCamera(38, container.clientWidth / container.clientHeight, 0.01, 200);
    const orthographicCamera = new THREE.OrthographicCamera(-5, 5, 5, -5, 0.01, 1000);
    let activeCamera = perspectiveCamera;
    const controls = new OrbitControls(activeCamera, renderer.domElement);
    configureSolidWorksLikeControls(controls);
    const modelRaycaster = new THREE.Raycaster();
    const modelPointer = new THREE.Vector2();

    scene.add(new THREE.HemisphereLight(0xf0fbff, 0x17242d, 0.82));
    const key = new THREE.DirectionalLight(0xfff7eb, 3.0);
    key.position.set(6, 8, 7);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    key.shadow.camera.near = 0.1;
    key.shadow.camera.far = 45;
    key.shadow.camera.left = -14;
    key.shadow.camera.right = 14;
    key.shadow.camera.top = 14;
    key.shadow.camera.bottom = -14;
    key.shadow.bias = -0.00035;
    key.shadow.normalBias = 0.025;
    scene.add(key);
    const fill = new THREE.DirectionalLight(0xa8e9ff, 0.62);
    fill.position.set(-5, 4, -5);
    scene.add(fill);
    const rim = new THREE.DirectionalLight(0x67dfff, 1.45);
    rim.position.set(-4, 6, 7);
    scene.add(rim);

    const dracoLoader = new DRACOLoader();
    dracoLoader.setDecoderPath('/twin-assets/draco/');
    dracoLoader.setDecoderConfig({ type: 'wasm' });
    dracoLoader.preload();

    const loader = new GLTFLoader();
    loader.setDRACOLoader(dracoLoader);

    let currentModel = null;
    let motionController = null;
    let resetView = () => {};
    let fitView = () => {};
    emitViewerStatus({ step: '开始加载五个总装状态' });

    Promise.all(poseDefs.map(async (pose, index) => {
      emitViewerStatus({ step: `加载总装 ${index + 1}/${poseDefs.length}：${pose.label}` });
       const gltf = await loadGltf(loader, pose.url);
       preserveAndRepairMaterials(gltf.scene);
       prepareInteractiveMaterials(gltf.scene);
       addMajorStructureEdges(gltf.scene);
      return { ...pose, root: gltf.scene };
    })).then((loadedPoses) => {
      try {
        const sharedNormalization = calculateAssemblyNormalization(loadedPoses[0].root);
        const poseModels = loadedPoses.map((pose, index) => {
          const model = normalizeAssembly(pose.root, sharedNormalization);
          model.name = pose.label;
          model.visible = index === 0;
          return { ...pose, model };
        });
        currentModel = new THREE.Group();
        currentModel.name = 'die_bonding_pose_models';
        poseModels.forEach((pose) => currentModel.add(pose.model));
        scene.add(currentModel);
        scene.add(createContactShadowPlane(poseModels[0].model));
        motionController = createPoseSequenceController(poseModels);
        frameCamera(perspectiveCamera, controls, poseModels[0].model);
        resetView = () => {
          if (activeCamera.isOrthographicCamera) frameOrthographicCamera(activeCamera, controls, poseModels[0].model, container.clientWidth / Math.max(container.clientHeight, 1));
          else frameCamera(activeCamera, controls, poseModels[0].model);
          controls.cursor.copy(controls.target);
        };
        fitView = resetView;
      } catch (error) {
        emitViewerStatus({
          missing: ['model_setup_failed'],
          step: `模型初始化失败：${error?.message || 'unknown error'}`,
        });
        console.error(error);
      }
    }).catch((error) => {
      emitViewerStatus({
        missing: ['model_load_failed'],
        step: `加载失败：${error?.message || 'GLB/Draco error'}`,
      });
      console.error(error);
    });

    function resize() {
      const aspect = container.clientWidth / Math.max(container.clientHeight, 1);
      perspectiveCamera.aspect = aspect;
      perspectiveCamera.updateProjectionMatrix();
      if (activeCamera.isOrthographicCamera) {
        const halfHeight = (activeCamera.top - activeCamera.bottom) / 2;
        activeCamera.left = -halfHeight * aspect;
        activeCamera.right = halfHeight * aspect;
        activeCamera.updateProjectionMatrix();
      }
      renderer.setSize(container.clientWidth, container.clientHeight);
    }

    function handleKeyDown(event) {
      if (!currentModel) return;
      const keyName = event.key.toLowerCase();
      if (keyName === 'r') resetView();
      if (keyName === 'f') fitView();
      if (keyName === '1') setCameraView(activeCamera, controls, currentModel, 'front');
      if (keyName === '2') setCameraView(activeCamera, controls, currentModel, 'top');
      if (keyName === '3') setCameraView(activeCamera, controls, currentModel, 'right');
      if (keyName === '4') setCameraView(activeCamera, controls, currentModel, 'iso');
    }

    function handleModelDoubleClick(event) {
      if (!currentModel) return;
      const rect = renderer.domElement.getBoundingClientRect();
      modelPointer.set(
        ((event.clientX - rect.left) / Math.max(rect.width, 1)) * 2 - 1,
        -((event.clientY - rect.top) / Math.max(rect.height, 1)) * 2 + 1,
      );
      modelRaycaster.setFromCamera(modelPointer, activeCamera);
      const hit = modelRaycaster.intersectObject(currentModel, true).find(({ object }) => {
        if (!object.visible || !object.isMesh || !object.material) return false;
        let ancestor = object.parent;
        while (ancestor && ancestor !== currentModel) {
          if (!ancestor.visible) return false;
          ancestor = ancestor.parent;
        }
        const materials = Array.isArray(object.material) ? object.material : [object.material];
        return materials.some((material) => (material.opacity ?? 1) > 0.05);
      });
      if (!hit) return;
      controls.target.copy(hit.point);
      controls.cursor.copy(hit.point);
      controls.update();
    }

    function handleMotionCommand(event) {
      if (!motionController) return;
      const command = event.detail?.command;
      const detail = event.detail || {};
      if (command === 'play') motionController.play();
      if (command === 'pause') motionController.pause();
      if (command === 'reset') motionController.reset();
      if (command === 'calibrate') {
        motionController.applyCalibration(
          detail.group || 'suction',
          new THREE.Vector3(
            Number(detail.x) || 0,
            Number(detail.y) || 0,
            Number(detail.z) || 0,
          ),
          detail.nodeUuid || '',
        );
      }
      if (command === 'candidate') {
        motionController.setCandidateEnabled(detail.key, detail.enabled);
      }
      if (command === 'bindCandidate') {
        motionController.setCandidateBinding(detail.key, detail.nodeUuid || '');
      }
      if (command === 'scale') {
        motionController.setMotionScale(detail.value);
      }
      if (command === 'pose') {
        motionController.showPose(detail.pose);
      }
      if (command === 'displayMode' && currentModel) {
        const mode = ['normal', 'xray', 'detection', 'trajectory'].includes(detail.mode) ? detail.mode : 'normal';
        setModelDisplayMode(currentModel, mode);
        twinOverlay.setMode(mode);
      }
      if (command === 'telemetry') {
        twinOverlay.updateSpatial(detail.spatial || {}, detail.telemetry || {}, detail.processStage || '');
      }
      if (command === 'view' && currentModel) setCameraView(activeCamera, controls, currentModel, detail.view || 'iso');
      if (command === 'fitView') fitView();
      if (command === 'projection' && currentModel) {
        const nextCamera = detail.mode === 'orthographic' ? orthographicCamera : perspectiveCamera;
        if (nextCamera !== activeCamera) {
          nextCamera.position.copy(activeCamera.position);
          nextCamera.quaternion.copy(activeCamera.quaternion);
          nextCamera.up.copy(activeCamera.up);
          activeCamera = nextCamera;
          controls.object = activeCamera;
          if (activeCamera.isOrthographicCamera) frameOrthographicCamera(activeCamera, controls, currentModel, container.clientWidth / Math.max(container.clientHeight, 1));
          else frameCamera(activeCamera, controls, currentModel);
          controls.update();
        }
      }
      if (command === 'pick') motionController.setProfile('pick');
      if (command === 'testLift') motionController.setProfile('testLift');
      if (command === 'good') motionController.setProfile('good');
      if (command === 'bad') motionController.setProfile('bad');
    }

    function handleRuntimeError(event) {
      emitViewerStatus({
        missing: ['runtime_error'],
        step: `运行错误：${event.message || 'unknown error'}`,
      });
    }

    function handleUnhandledRejection(event) {
      const reason = event.reason?.message || event.reason || 'unknown rejection';
      emitViewerStatus({
        missing: ['runtime_error'],
        step: `运行错误：${reason}`,
      });
    }

    window.addEventListener('resize', resize);
    window.addEventListener('keydown', handleKeyDown);
    renderer.domElement.addEventListener('dblclick', handleModelDoubleClick);
    window.addEventListener('die-motion-command', handleMotionCommand);
    window.addEventListener('error', handleRuntimeError);
    window.addEventListener('unhandledrejection', handleUnhandledRejection);
    const clock = new THREE.Clock();
    let raf = 0;
    function tick() {
      const delta = Math.min(0.05, clock.getDelta());
      if (motionController) motionController.update(delta);
      twinOverlay.update(delta);
      controls.update();
      renderer.render(scene, activeCamera);
      raf = requestAnimationFrame(tick);
    }
    tick();

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener('resize', resize);
      window.removeEventListener('keydown', handleKeyDown);
      renderer.domElement.removeEventListener('dblclick', handleModelDoubleClick);
      window.removeEventListener('die-motion-command', handleMotionCommand);
      window.removeEventListener('error', handleRuntimeError);
      window.removeEventListener('unhandledrejection', handleUnhandledRejection);
      controls.dispose();
      dracoLoader.dispose();
      renderer.dispose();
      container.removeChild(renderer.domElement);
    };
  }, []);

  return <div className="scene-wrap single-model-viewer" ref={containerRef} />;
}
