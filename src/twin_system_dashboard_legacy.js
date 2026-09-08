(function () {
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

  const statusLightText = {
    green: "绿色 / 执行补偿",
    yellow: "黄色 / 减速重拍",
    red: "红色 / 报警锁定",
    blue: "蓝色 / 恢复中",
    gray: "灰色 / 待机",
  };

  const state = {
    frame_id: 0,
    source_type: "synthetic_demo",
    decision: "execute_compensation",
    fsm_state: "NORMAL",
    Q: 0.99,
    dx_mm: 0.0,
    dy_mm: 0.0,
    dtheta_deg: 0.0,
    command_applied: {},
    residual_before_mm: 0.0,
    residual_after_mm: null,
    compensation_executed: false,
    plant_mode: "realistic",
    recapture_count: 0,
    anomaly_count: 0,
    decision_reason: "",
    fsm_reason: "",
    latency_ms: 0.0,
    status_light: "gray",
    anomaly_type: "none",
  };
  let currentMode = "live";
  let latestLiveState = null;

  const demoStates = {
    normal: {
      frame_id: 101,
      source_type: "manual_demo",
      decision: "execute_compensation",
      fsm_state: "NORMAL",
      Q: 0.988,
      dx_mm: 0.82,
      dy_mm: -1.46,
      dtheta_deg: -0.82,
      command_applied: {
        dx_command_mm: -0.79,
        dy_command_mm: 1.42,
        dtheta_command_deg: 0.79,
      },
      residual_before_mm: 1.675,
      residual_after_mm: 0.036,
      compensation_executed: true,
      plant_mode: "realistic",
      recapture_count: 0,
      anomaly_count: 0,
      decision_reason: "EXECUTE | Q_OK | POSE_OK",
      fsm_reason: "FSM_NORMAL",
      latency_ms: 13.4,
      status_light: "green",
      anomaly_type: "none",
    },
    recapture: {
      frame_id: 102,
      source_type: "manual_demo",
      decision: "slowdown_recapture",
      fsm_state: "RECOVERING",
      Q: 0.812,
      dx_mm: 0.24,
      dy_mm: 0.31,
      dtheta_deg: 0.11,
      command_applied: {
        dx_command_mm: 0.0,
        dy_command_mm: 0.0,
        dtheta_command_deg: 0.0,
      },
      residual_before_mm: 0.392,
      residual_after_mm: null,
      compensation_executed: false,
      plant_mode: "realistic",
      recapture_count: 1,
      anomaly_count: 0,
      decision_reason: "RECAPTURE | Q_LOW",
      fsm_reason: "FSM_RECOVERING",
      latency_ms: 14.2,
      status_light: "blue",
      anomaly_type: "none",
    },
    alarm: {
      frame_id: 103,
      source_type: "manual_demo",
      decision: "alarm_rotation_anomaly",
      fsm_state: "ALARM_LOCKED",
      Q: 0.701,
      dx_mm: 1.16,
      dy_mm: 0.48,
      dtheta_deg: 3.48,
      command_applied: {
        dx_command_mm: 0.0,
        dy_command_mm: 0.0,
        dtheta_command_deg: 0.0,
      },
      residual_before_mm: 1.255,
      residual_after_mm: null,
      compensation_executed: false,
      plant_mode: "realistic",
      recapture_count: 0,
      anomaly_count: 2,
      decision_reason: "ALARM | ROT_LIMIT",
      fsm_reason: "FSM_LOCKED",
      latency_ms: 13.9,
      status_light: "red",
      anomaly_type: "rotation_anomaly",
    },
  };

  function clamp(value, min, max) {
    return Math.min(Math.max(value, min), max);
  }

  const canvas = document.getElementById("viewerCanvas");
  const viewerMeta = document.getElementById("viewerMeta");
  viewerMeta.textContent = "SYS INIT...";

  const engine = new BABYLON.Engine(canvas, true, { preserveDrawingBuffer: true, stencil: true });
  const scene = new BABYLON.Scene(engine);
  scene.clearColor = new BABYLON.Color4(0.97, 0.985, 1.0, 1.0);

  const camera = new BABYLON.ArcRotateCamera("camera", -Math.PI / 2.45, 1.02, 24, new BABYLON.Vector3(0, 0.8, 0), scene);
  camera.attachControl(canvas, true);
  camera.lowerRadiusLimit = 8;
  camera.upperRadiusLimit = 36;
  camera.wheelPrecision = 20;

  const cameraPresets = {
    overview: { alpha: -Math.PI / 2.45, beta: 1.02, radius: 24, target: new BABYLON.Vector3(0, 0.8, 0) },
    top: { alpha: -Math.PI / 2, beta: 0.28, radius: 21, target: new BABYLON.Vector3(0, 0.2, 0) },
    head: { alpha: -Math.PI / 2.9, beta: 1.18, radius: 12.5, target: new BABYLON.Vector3(0.0, 1.0, 0.2) },
  };

  new BABYLON.HemisphericLight("hemi", new BABYLON.Vector3(0, 1, 0), scene).intensity = 0.95;
  const light2 = new BABYLON.DirectionalLight("dir", new BABYLON.Vector3(-0.4, -1, -0.2), scene);
  light2.position = new BABYLON.Vector3(8, 14, 10);
  light2.intensity = 0.8;

  const ground = BABYLON.MeshBuilder.CreateGround("ground", { width: 24, height: 18 }, scene);
  const groundMat = new BABYLON.StandardMaterial("groundMat", scene);
  groundMat.diffuseColor = new BABYLON.Color3(0.93, 0.96, 1.0);
  groundMat.specularColor = BABYLON.Color3.Black();
  ground.material = groundMat;

  const basePlate = BABYLON.MeshBuilder.CreateBox("basePlate", { width: 9.5, depth: 6.2, height: 0.5 }, scene);
  basePlate.position.y = 0.25;
  const baseMat = new BABYLON.StandardMaterial("baseMat", scene);
  baseMat.diffuseColor = new BABYLON.Color3(0.86, 0.89, 0.94);
  baseMat.specularColor = new BABYLON.Color3(0.2, 0.2, 0.2);
  basePlate.material = baseMat;

  const workpiece = BABYLON.MeshBuilder.CreateBox("workpiece", { width: 2.0, depth: 2.0, height: 0.12 }, scene);
  workpiece.position = new BABYLON.Vector3(1.9, 0.63, 0.8);
  const workMat = new BABYLON.StandardMaterial("workMat", scene);
  workMat.diffuseColor = new BABYLON.Color3(0.42, 0.77, 0.29);
  workpiece.material = workMat;

  const nominalWorkpiece = BABYLON.MeshBuilder.CreateBox("nominalWorkpiece", { width: 2.0, depth: 2.0, height: 0.04 }, scene);
  nominalWorkpiece.position = new BABYLON.Vector3(1.9, 0.61, 0.8);
  const nominalMat = new BABYLON.StandardMaterial("nominalMat", scene);
  nominalMat.diffuseColor = new BABYLON.Color3(0.58, 0.64, 0.72);
  nominalMat.alpha = 0.35;
  nominalWorkpiece.material = nominalMat;

  const markBoard = BABYLON.MeshBuilder.CreateBox("markBoard", { width: 2.3, depth: 1.8, height: 0.08 }, scene);
  markBoard.position = new BABYLON.Vector3(-1.8, 0.61, 0.8);
  const markMat = new BABYLON.StandardMaterial("markMat", scene);
  markMat.diffuseColor = new BABYLON.Color3(0.95, 0.80, 0.38);
  markBoard.material = markMat;

  const redTray = BABYLON.MeshBuilder.CreateBox("redTray", { width: 1.0, depth: 0.8, height: 0.12 }, scene);
  redTray.position = new BABYLON.Vector3(0.2, 0.63, 0.82);
  const redTrayMat = new BABYLON.StandardMaterial("redTrayMat", scene);
  redTrayMat.diffuseColor = new BABYLON.Color3(0.96, 0.37, 0.37);
  redTray.material = redTrayMat;

  const greenTray = BABYLON.MeshBuilder.CreateBox("greenTray", { width: 1.4, depth: 1.0, height: 0.12 }, scene);
  greenTray.position = new BABYLON.Vector3(1.95, 0.63, 0.82);
  const greenTrayMat = new BABYLON.StandardMaterial("greenTrayMat", scene);
  greenTrayMat.diffuseColor = new BABYLON.Color3(0.44, 0.79, 0.34);
  greenTray.material = greenTrayMat;

  const ngBlock = BABYLON.MeshBuilder.CreateBox("ngBlock", { width: 0.38, depth: 0.38, height: 0.2 }, scene);
  ngBlock.position = new BABYLON.Vector3(-0.6, 0.66, 0.82);
  const ngMat = new BABYLON.StandardMaterial("ngMat", scene);
  ngMat.diffuseColor = new BABYLON.Color3(0.18, 0.2, 0.24);
  ngBlock.material = ngMat;

  const towerStem = BABYLON.MeshBuilder.CreateCylinder("towerStem", { diameter: 0.16, height: 1.3 }, scene);
  towerStem.position = new BABYLON.Vector3(3.6, 0.85, -2.0);
  const stemMat = new BABYLON.StandardMaterial("stemMat", scene);
  stemMat.diffuseColor = new BABYLON.Color3(0.48, 0.53, 0.6);
  towerStem.material = stemMat;

  const towerLamp = BABYLON.MeshBuilder.CreateSphere("towerLamp", { diameter: 0.44 }, scene);
  towerLamp.position = new BABYLON.Vector3(3.6, 1.66, -2.0);
  const lampMat = new BABYLON.StandardMaterial("lampMat", scene);
  lampMat.diffuseColor = new BABYLON.Color3(0.6, 0.64, 0.69);
  lampMat.emissiveColor = new BABYLON.Color3(0.25, 0.25, 0.3);
  towerLamp.material = lampMat;

  const beforeLine = BABYLON.MeshBuilder.CreateLines("beforeLine", {
    points: [new BABYLON.Vector3(1.9, 0.95, 0.8), new BABYLON.Vector3(2.6, 0.95, 0.8)]
  }, scene);
  beforeLine.color = new BABYLON.Color3(0.94, 0.27, 0.27);
  const commandLine = BABYLON.MeshBuilder.CreateLines("commandLine", {
    points: [new BABYLON.Vector3(1.9, 1.18, 0.8), new BABYLON.Vector3(2.5, 1.18, 0.8)]
  }, scene);
  commandLine.color = new BABYLON.Color3(0.15, 0.39, 0.92);

  const dynamicObjects = {};
  const rigRoot = new BABYLON.TransformNode("rigRoot", scene);

  function makeMat(name, r, g, b) {
    const mat = new BABYLON.StandardMaterial(name, scene);
    mat.diffuseColor = new BABYLON.Color3(r, g, b);
    mat.specularColor = new BABYLON.Color3(0.12, 0.12, 0.12);
    return mat;
  }

  const frameWhiteMat = makeMat("frameWhiteMat", 0.93, 0.95, 0.98);
  const railMat = makeMat("railMat", 0.62, 0.67, 0.76);
  const bridgeMat = makeMat("bridgeMat", 0.74, 0.79, 0.88);
  const cabinetMat = makeMat("cabinetMat", 0.88, 0.91, 0.96);
  const cameraMat = makeMat("cameraMat", 0.2, 0.22, 0.28);
  const accentMat = makeMat("accentMat", 0.15, 0.39, 0.92);
  const cableMat = makeMat("cableMat", 0.1, 0.1, 0.12);
  const footMat = makeMat("footMat", 0.55, 0.58, 0.64);

  function parentTo(mesh, parent, x, y, z) {
    mesh.parent = parent;
    mesh.position = new BABYLON.Vector3(x, y, z);
    return mesh;
  }

  function buildEngineeringRig() {
    const cabinet = parentTo(BABYLON.MeshBuilder.CreateBox("cabinet", { width: 10.2, depth: 6.8, height: 2.2 }, scene), rigRoot, 0, -0.85, 0);
    cabinet.material = cabinetMat;
    const cabinetTop = parentTo(BABYLON.MeshBuilder.CreateBox("cabinetTop", { width: 10.3, depth: 6.9, height: 0.12 }, scene), rigRoot, 0, 0.31, 0);
    cabinetTop.material = frameWhiteMat;
    const leftFeed = parentTo(BABYLON.MeshBuilder.CreateBox("leftFeed", { width: 2.2, depth: 1.4, height: 0.32 }, scene), rigRoot, -6.1, 0.16, 0);
    const rightUnload = parentTo(BABYLON.MeshBuilder.CreateBox("rightUnload", { width: 2.2, depth: 1.4, height: 0.32 }, scene), rigRoot, 6.1, 0.16, 0);
    leftFeed.material = baseMat;
    rightUnload.material = baseMat;
    const leftRailGuide = parentTo(BABYLON.MeshBuilder.CreateBox("leftRailGuide", { width: 2.3, depth: 0.14, height: 0.2 }, scene), rigRoot, -6.1, 0.42, 0.55);
    const leftRailGuide2 = parentTo(BABYLON.MeshBuilder.CreateBox("leftRailGuide2", { width: 2.3, depth: 0.14, height: 0.2 }, scene), rigRoot, -6.1, 0.42, -0.55);
    const rightRailGuide = parentTo(BABYLON.MeshBuilder.CreateBox("rightRailGuide", { width: 2.3, depth: 0.14, height: 0.2 }, scene), rigRoot, 6.1, 0.42, 0.55);
    const rightRailGuide2 = parentTo(BABYLON.MeshBuilder.CreateBox("rightRailGuide2", { width: 2.3, depth: 0.14, height: 0.2 }, scene), rigRoot, 6.1, 0.42, -0.55);
    [leftRailGuide, leftRailGuide2, rightRailGuide, rightRailGuide2].forEach((m) => { m.material = railMat; });
    const doorLine = parentTo(BABYLON.MeshBuilder.CreateBox("doorLine", { width: 0.06, depth: 0.1, height: 1.7 }, scene), rigRoot, 0, -0.82, 3.39);
    doorLine.material = railMat;
    const leftHandle = parentTo(BABYLON.MeshBuilder.CreateBox("leftHandle", { width: 0.08, depth: 0.12, height: 0.42 }, scene), rigRoot, -0.55, -0.7, 3.42);
    const rightHandle = parentTo(BABYLON.MeshBuilder.CreateBox("rightHandle", { width: 0.08, depth: 0.12, height: 0.42 }, scene), rigRoot, 0.55, -0.7, 3.42);
    leftHandle.material = footMat;
    rightHandle.material = footMat;
    const wheel1 = parentTo(BABYLON.MeshBuilder.CreateCylinder("wheel1", { diameter: 0.28, height: 0.18 }, scene), rigRoot, -4.6, -1.92, 2.9);
    const wheel2 = parentTo(BABYLON.MeshBuilder.CreateCylinder("wheel2", { diameter: 0.28, height: 0.18 }, scene), rigRoot, 4.6, -1.92, 2.9);
    const wheel3 = parentTo(BABYLON.MeshBuilder.CreateCylinder("wheel3", { diameter: 0.28, height: 0.18 }, scene), rigRoot, -4.6, -1.92, -2.9);
    const wheel4 = parentTo(BABYLON.MeshBuilder.CreateCylinder("wheel4", { diameter: 0.28, height: 0.18 }, scene), rigRoot, 4.6, -1.92, -2.9);
    [wheel1, wheel2, wheel3, wheel4].forEach((m) => {
      m.rotation.z = Math.PI / 2;
      m.material = footMat;
    });

    const leftRail = parentTo(BABYLON.MeshBuilder.CreateBox("leftRail", { width: 0.6, depth: 6.6, height: 0.42 }, scene), rigRoot, -3.15, 1.08, 0);
    leftRail.material = railMat;
    const rightRail = parentTo(BABYLON.MeshBuilder.CreateBox("rightRail", { width: 0.6, depth: 6.6, height: 0.42 }, scene), rigRoot, 3.15, 1.08, 0);
    rightRail.material = railMat;

    const leftColumnFront = parentTo(BABYLON.MeshBuilder.CreateBox("leftColumnFront", { width: 0.42, depth: 0.42, height: 1.75 }, scene), rigRoot, -3.15, 0.875, 2.72);
    const leftColumnRear = parentTo(BABYLON.MeshBuilder.CreateBox("leftColumnRear", { width: 0.42, depth: 0.42, height: 1.75 }, scene), rigRoot, -3.15, 0.875, -2.72);
    const rightColumnFront = parentTo(BABYLON.MeshBuilder.CreateBox("rightColumnFront", { width: 0.42, depth: 0.42, height: 1.75 }, scene), rigRoot, 3.15, 0.875, 2.72);
    const rightColumnRear = parentTo(BABYLON.MeshBuilder.CreateBox("rightColumnRear", { width: 0.42, depth: 0.42, height: 1.75 }, scene), rigRoot, 3.15, 0.875, -2.72);
    [leftColumnFront, leftColumnRear, rightColumnFront, rightColumnRear].forEach((m) => { m.material = frameWhiteMat; });

    const bridge = parentTo(BABYLON.MeshBuilder.CreateBox("bridge", { width: 7.2, depth: 0.52, height: 0.42 }, scene), rigRoot, 0, 1.48, 0);
    bridge.material = bridgeMat;
    const frontGuard = parentTo(BABYLON.MeshBuilder.CreateBox("frontGuard", { width: 10.4, depth: 0.08, height: 1.6 }, scene), rigRoot, 0, 1.1, 3.42);
    const rearGuard = parentTo(BABYLON.MeshBuilder.CreateBox("rearGuard", { width: 10.4, depth: 0.08, height: 1.6 }, scene), rigRoot, 0, 1.1, -3.42);
    const leftGuard = parentTo(BABYLON.MeshBuilder.CreateBox("leftGuard", { width: 0.08, depth: 6.8, height: 1.6 }, scene), rigRoot, -5.12, 1.1, 0);
    const rightGuard = parentTo(BABYLON.MeshBuilder.CreateBox("rightGuard", { width: 0.08, depth: 6.8, height: 1.6 }, scene), rigRoot, 5.12, 1.1, 0);
    [frontGuard, rearGuard, leftGuard, rightGuard].forEach((m) => {
      m.material = frameWhiteMat;
      m.visibility = 0.28;
    });
    const frontBeam = parentTo(BABYLON.MeshBuilder.CreateBox("frontBeam", { width: 10.4, depth: 0.14, height: 0.16 }, scene), rigRoot, 0, 1.95, 3.34);
    const rearBeam = parentTo(BABYLON.MeshBuilder.CreateBox("rearBeam", { width: 10.4, depth: 0.14, height: 0.16 }, scene), rigRoot, 0, 1.95, -3.34);
    const leftBeam = parentTo(BABYLON.MeshBuilder.CreateBox("leftBeam", { width: 0.14, depth: 6.8, height: 0.16 }, scene), rigRoot, -5.04, 1.95, 0);
    const rightBeam = parentTo(BABYLON.MeshBuilder.CreateBox("rightBeam", { width: 0.14, depth: 6.8, height: 0.16 }, scene), rigRoot, 5.04, 1.95, 0);
    [frontBeam, rearBeam, leftBeam, rightBeam].forEach((m) => { m.material = frameWhiteMat; });

    const cableTrack = parentTo(BABYLON.MeshBuilder.CreateBox("cableTrack", { width: 5.9, depth: 0.26, height: 0.2 }, scene), rigRoot, -0.15, 1.82, -0.68);
    cableTrack.material = cableMat;

    const leftSideMotor = parentTo(BABYLON.MeshBuilder.CreateBox("leftSideMotor", { width: 0.65, depth: 1.1, height: 0.65 }, scene), rigRoot, -3.65, 1.25, -2.9);
    const rightAxisMotor = parentTo(BABYLON.MeshBuilder.CreateBox("rightAxisMotor", { width: 0.72, depth: 0.9, height: 0.72 }, scene), rigRoot, 3.85, 1.25, 2.85);
    leftSideMotor.material = cameraMat;
    rightAxisMotor.material = cameraMat;

    const xCarriage = new BABYLON.TransformNode("xCarriage", scene);
    xCarriage.parent = rigRoot;
    xCarriage.position = new BABYLON.Vector3(0, 1.26, 0);
    dynamicObjects.gantry_xy = xCarriage;

    const carriageBlock = parentTo(BABYLON.MeshBuilder.CreateBox("carriageBlock", { width: 0.9, depth: 1.1, height: 0.52 }, scene), xCarriage, 0, 0, 0);
    carriageBlock.material = bridgeMat;
    const zAxis = parentTo(BABYLON.MeshBuilder.CreateBox("zAxis", { width: 0.42, depth: 0.42, height: 1.7 }, scene), xCarriage, 0, -0.9, 0);
    zAxis.material = railMat;
    const nozzleHead = parentTo(BABYLON.MeshBuilder.CreateCylinder("nozzleHead", { diameterTop: 0.18, diameterBottom: 0.08, height: 0.72 }, scene), xCarriage, 0, -1.95, 0);
    nozzleHead.material = accentMat;
    dynamicObjects.nozzleHead = nozzleHead;
    const nozzleBody = parentTo(BABYLON.MeshBuilder.CreateBox("nozzleBody", { width: 0.36, depth: 0.36, height: 0.8 }, scene), xCarriage, 0, -1.25, 0);
    nozzleBody.material = frameWhiteMat;

    const cameraRig = new BABYLON.TransformNode("cameraRig", scene);
    cameraRig.parent = xCarriage;
    cameraRig.position = new BABYLON.Vector3(-0.65, -0.38, 0.55);
    dynamicObjects.top_camera = cameraRig;
    const cameraBody = parentTo(BABYLON.MeshBuilder.CreateBox("cameraBody", { width: 0.56, depth: 0.56, height: 0.48 }, scene), cameraRig, 0, 0, 0);
    cameraBody.material = cameraMat;
    const lens = parentTo(BABYLON.MeshBuilder.CreateCylinder("cameraLens", { diameter: 0.26, height: 0.42 }, scene), cameraRig, 0, -0.38, 0);
    lens.rotation.x = Math.PI / 2;
    lens.material = frameWhiteMat;
    const lightRing = parentTo(BABYLON.MeshBuilder.CreateTorus("lightRing", { diameter: 0.54, thickness: 0.08, tessellation: 28 }, scene), cameraRig, 0, -0.38, 0);
    lightRing.rotation.x = Math.PI / 2;
    lightRing.material = accentMat;

    const supportArm = parentTo(BABYLON.MeshBuilder.CreateBox("supportArm", { width: 0.28, depth: 0.8, height: 0.24 }, scene), cameraRig, -0.2, 0.15, 0.1);
    supportArm.rotation.z = 0.28;
    supportArm.material = frameWhiteMat;
    const serviceCabinet = parentTo(BABYLON.MeshBuilder.CreateBox("serviceCabinet", { width: 1.5, depth: 1.2, height: 2.0 }, scene), rigRoot, 0, -0.68, -4.65);
    serviceCabinet.material = cabinetMat;
    const aoiBlock = parentTo(BABYLON.MeshBuilder.CreateBox("aoiBlock", { width: 1.0, depth: 1.0, height: 0.8 }, scene), rigRoot, 6.65, 0.56, -1.9);
    aoiBlock.material = bridgeMat;
  }

  function applyCameraPreset(name) {
    const preset = cameraPresets[name] || cameraPresets.overview;
    BABYLON.Animation.CreateAndStartAnimation("cam-alpha", camera, "alpha", 60, 20, camera.alpha, preset.alpha, 0);
    BABYLON.Animation.CreateAndStartAnimation("cam-beta", camera, "beta", 60, 20, camera.beta, preset.beta, 0);
    BABYLON.Animation.CreateAndStartAnimation("cam-radius", camera, "radius", 60, 20, camera.radius, preset.radius, 0);
    BABYLON.Animation.CreateAndStartAnimation("cam-target-x", camera.target, "x", 60, 20, camera.target.x, preset.target.x, 0);
    BABYLON.Animation.CreateAndStartAnimation("cam-target-y", camera.target, "y", 60, 20, camera.target.y, preset.target.y, 0);
    BABYLON.Animation.CreateAndStartAnimation("cam-target-z", camera.target, "z", 60, 20, camera.target.z, preset.target.z, 0);
    const buttons = document.querySelectorAll(".view-btn");
    buttons.forEach(function (btn) {
      btn.classList.toggle("active", btn.getAttribute("data-view-preset") === name);
    });
  }

  function setStatusClass(el, status) {
    el.className = "status-pill " + (
      status === "green" ? "status-green" :
      status === "yellow" ? "status-yellow" :
      status === "red" ? "status-red" :
      status === "blue" ? "status-blue" : "status-gray"
    );
  }

  function updateFlow() {
    const steps = document.querySelectorAll(".flow-step");
    for (let i = 0; i < steps.length; i += 1) {
      steps[i].classList.add("active");
    }
  }

  function toListItems(values) {
    return values.map(function (v) { return "<li>" + v + "</li>"; }).join("");
  }

  function updateRightPanel(frameState) {
    document.getElementById("metricQ").textContent = Number(frameState.Q || 0).toFixed(3);
    document.getElementById("metricDecision").textContent = decisionText[frameState.decision] || frameState.decision || "-";
    document.getElementById("metricFSM").textContent = fsmText[frameState.fsm_state] || frameState.fsm_state || "-";

    const lightCard = document.getElementById("statusLightCard");
    setStatusClass(lightCard, frameState.status_light || "gray");
    lightCard.textContent = statusLightText[frameState.status_light] || "状态灯";

    const recaptureCard = document.getElementById("recaptureCard");
    setStatusClass(recaptureCard, frameState.recapture_count > 0 ? "yellow" : "gray");
    recaptureCard.textContent = "重拍计数：" + (frameState.recapture_count ?? 0);

    const anomalyCard = document.getElementById("anomalyCard");
    setStatusClass(anomalyCard, frameState.anomaly_count > 0 ? "red" : "gray");
    anomalyCard.textContent = "异常计数：" + (frameState.anomaly_count ?? 0);

    const q = clamp(Number(frameState.Q || 0), 0, 1);
    document.getElementById("qText").textContent = q.toFixed(3);
    document.getElementById("qFill").style.width = (q * 100) + "%";

    const latency = Number(frameState.latency_ms || 0);
    document.getElementById("latencyText").textContent = latency.toFixed(2) + " ms";
    document.getElementById("latencyFill").style.width = (clamp(latency / 35, 0, 1) * 100) + "%";

    document.getElementById("decisionSummary").innerHTML =
      "<strong>DEC</strong><div>" + (frameState.decision_reason || "-") + "</div>" +
      "<strong>FSM</strong><div>" + (frameState.fsm_reason || "-") + "</div>" +
      "<strong>ANOM</strong><div>" + (frameState.anomaly_type || "none") + "</div>" +
      "<strong>SRC</strong><div>" + (frameState.source_type || "-") + "</div>";
    updateFlow();
  }

  function updateViewerSummary(frameState) {
    const dx = Number(frameState.dx_mm || 0);
    const dy = Number(frameState.dy_mm || 0);
    const dthetaDeg = Number(frameState.dtheta_deg || 0);
    const cmd = frameState.command_applied || {};
    const cmdDx = Number(cmd.dx_command_mm || 0);
    const cmdDy = Number(cmd.dy_command_mm || 0);
    const cmdTheta = Number(cmd.dtheta_command_deg || 0);

    viewerMeta.textContent =
      "FRAME " + (frameState.frame_id ?? "-") + " | " + (decisionText[frameState.decision] || frameState.decision || "-") + "\n" +
      "FSM " + (fsmText[frameState.fsm_state] || frameState.fsm_state || "-") + " | Q=" + Number(frameState.Q || 0).toFixed(3) + "\n" +
      "SRC " + (frameState.source_type || "-") + " | PLANT=" + (frameState.plant_mode || "-");

    document.getElementById("badgePose").innerHTML =
      "<strong>当前偏差</strong><br>ΔX=" + dx.toFixed(3) + " mm | ΔY=" + dy.toFixed(3) + " mm | Δθ=" + dthetaDeg.toFixed(3) + "°";
    document.getElementById("badgeCommand").innerHTML =
      "<strong>补偿指令</strong><br>dx=" + cmdDx.toFixed(3) + " | dy=" + cmdDy.toFixed(3) + " | dθ=" + cmdTheta.toFixed(3) + "°";
    document.getElementById("badgePlant").innerHTML =
      "<strong>残差 / 执行器</strong><br>前=" + Number(frameState.residual_before_mm || 0).toFixed(3) + " mm | 后=" +
      (frameState.residual_after_mm == null ? "未执行" : Number(frameState.residual_after_mm).toFixed(3) + " mm");
  }

  function updateLine(line, origin, dx, dy) {
    const x2 = origin.x + clamp(dx, -2.5, 2.5) * 0.35;
    const z2 = origin.z + clamp(dy, -2.5, 2.5) * 0.35;
    const points = [origin, new BABYLON.Vector3(x2, origin.y, z2)];
    BABYLON.MeshBuilder.CreateLines(null, { points: points, instance: line });
  }

  function update3D(frameState) {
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
    workpiece.rotation.y = BABYLON.Angle.FromDegrees(dthetaDeg).radians();

    updateLine(beforeLine, new BABYLON.Vector3(1.9, 0.95, 0.8), dx, dy);
    commandLine.setEnabled(exec);
    if (exec) {
      updateLine(commandLine, new BABYLON.Vector3(1.9, 1.18, 0.8), cmdDx, cmdDy);
    }

    let lampColor = new BABYLON.Color3(0.1, 0.66, 0.32);
    if (String(frameState.fsm_state) === "RECOVERING") lampColor = new BABYLON.Color3(0.2, 0.72, 1.0);
    else if (String(frameState.decision).startsWith("alarm")) lampColor = new BABYLON.Color3(0.91, 0.2, 0.17);
    else if (String(frameState.decision) === "slowdown_recapture") lampColor = new BABYLON.Color3(0.96, 0.77, 0.18);
    lampMat.diffuseColor = lampColor;
    lampMat.emissiveColor = lampColor.scale(0.65);

    if (dynamicObjects.gantry_xy) {
      dynamicObjects.gantry_xy.position.x = cmdDx * 0.32;
      dynamicObjects.gantry_xy.position.z = cmdDy * 0.32;
      dynamicObjects.gantry_xy.rotation.y = BABYLON.Angle.FromDegrees(cmdTheta * 0.3).radians();
    }
    if (dynamicObjects.top_camera) {
      dynamicObjects.top_camera.position.x = -0.65 + workpiece.position.x * 0.04;
      dynamicObjects.top_camera.position.z = 0.55 + workpiece.position.z * 0.04;
    }
  }

  function applyState(nextState) {
    Object.assign(state, nextState || {});
    updateViewerSummary(state);
    updateRightPanel(state);
    update3D(state);
  }

  function updateModeButtons() {
    const buttons = document.querySelectorAll(".mode-btn");
    buttons.forEach(function (btn) {
      const mode = btn.getAttribute("data-demo-mode");
      if (mode === currentMode) btn.classList.add("active");
      else btn.classList.remove("active");
    });
  }

  function setManualMode(mode) {
    currentMode = mode;
    if (mode === "live") {
      applyState(latestLiveState || state);
    } else {
      applyState(demoStates[mode]);
    }
    updateModeButtons();
  }

  async function refreshLatest() {
    const response = await fetch("/state/latest");
    if (!response.ok) throw new Error("无法获取最新状态");
    const payload = await response.json();
    latestLiveState = payload;
    if (currentMode === "live") {
      applyState(payload);
    }
  }

  async function loadHistory() {
    const response = await fetch("/state/history?limit=50");
    if (!response.ok) return;
    const payload = await response.json();
    const timeline = document.getElementById("timeline");
    const items = (payload.items || []).filter(function (item) {
      return String(item.anomaly_type || "none") !== "none";
    }).slice().reverse();
    if (!items.length) {
      timeline.innerHTML = '<div class="timeline-item"><strong>NO ALARM EVENT</strong><br>WAITING FOR ANOMALY FRAME</div>';
      return;
    }
    timeline.innerHTML = items.map(function (item) {
      return '<div class="timeline-item"><strong>帧 ' + item.frame_id + '</strong><br>' +
        '决策：' + (decisionText[item.decision] || item.decision) + '<br>' +
        '状态机：' + (fsmText[item.fsm_state] || item.fsm_state) + '<br>' +
        '异常：' + (item.anomaly_type || 'none') + '</div>';
    }).join("");
  }

  function resize() {
    engine.resize();
  }

  async function init() {
    try {
      viewerMeta.textContent = "BUILDING WORKCELL...";
      buildEngineeringRig();
      await refreshLatest();
      await loadHistory();
      const protocol = window.location.protocol === "https:" ? "wss" : "ws";
      const ws = new WebSocket(protocol + "://" + window.location.host + "/ws");
      ws.onmessage = async function (event) {
        try {
          const payload = JSON.parse(event.data);
          latestLiveState = payload;
          if (currentMode === "live") {
            applyState(payload);
          }
          await loadHistory();
        } catch (_error) {}
      };
      const buttons = document.querySelectorAll(".mode-btn");
      buttons.forEach(function (btn) {
        btn.addEventListener("click", function () {
          setManualMode(btn.getAttribute("data-demo-mode"));
        });
      });
      const viewButtons = document.querySelectorAll(".view-btn");
      viewButtons.forEach(function (btn) {
        btn.addEventListener("click", function () {
          applyCameraPreset(btn.getAttribute("data-view-preset"));
        });
      });
      applyCameraPreset("overview");
      setManualMode("live");
    } catch (error) {
      console.error(error);
      viewerMeta.textContent = "LOAD FAIL: " + (error && error.message ? error.message : error);
    }
  }

  window.addEventListener("resize", resize);
  engine.runRenderLoop(function () {
    scene.render();
  });

  init();
})();
