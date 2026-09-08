import React, { useEffect, useMemo, useRef, useState } from 'react';
import TwinScene from './TwinScene.jsx';

const FLOW_STEPS = [
  { key: 'pick', label: '上料吸取' },
  { key: 'lift', label: '载具转运' },
  { key: 'inspect', label: '飞拍检测' },
  { key: 'solve', label: '位姿解算' },
  { key: 'decision', label: '安全判定' },
  { key: 'output', label: '放置 / 分拣' },
];

const SCENARIOS = [
  { key: 'pass', label: '正常放行', command: 'good', stage: 'pass' },
  { key: 'retry', label: '降速重拍', command: 'bad', stage: 'retry' },
  { key: 'alarm', label: '异常锁定', command: 'bad', stage: 'alarm' },
];

const PRESENTATION_CASES = [
  { id: '4942aa5c14bf', kind: 'good', label: '良品流程', finalStage: 'pass' },
  { id: 'a0f729cffe62', kind: 'bad', label: '次品流程', finalStage: 'reject' },
];

const MAX_IMAGE_UPLOAD_BYTES = 24 * 1024 * 1024;
const SUPPORTED_IMAGE_EXTENSIONS = ['.bmp', '.jpg', '.jpeg', '.png'];

const MANUAL_STAGES = [
  { key: 'pick', label: '上料吸取', pose: 'pick', flowIndex: 0 },
  { key: 'lift', label: '载具转运', pose: 'lift', flowIndex: 1 },
  { key: 'inspect', label: '飞拍检测', pose: 'inspect', flowIndex: 2 },
  { key: 'solve', label: '位姿解算', pose: 'inspect', flowIndex: 3 },
  { key: 'decision', label: '安全判定', pose: 'inspect', flowIndex: 4 },
  { key: 'pass', label: '正常放行', pose: 'good', flowIndex: 5, level: 'OK' },
  { key: 'retry', label: '降速重拍', pose: 'bad', flowIndex: 4, level: 'RETRY' },
  { key: 'alarm', label: '异常锁定', pose: 'bad', flowIndex: 4, level: 'ALARM' },
  { key: 'reject', label: '次品分拣', pose: 'bad', flowIndex: 5, level: 'RETRY' },
];

function sendMotionCommand(command, detail = {}) {
  window.dispatchEvent(new CustomEvent('die-motion-command', { detail: { command, ...detail } }));
}

function safeNumber(value, fallback = 0) {
  if (value === null || value === undefined || value === '') return fallback;
  const number = Number(value);
  return Number.isFinite(number) ? number : fallback;
}

function formatNumber(value, digits = 3, suffix = '') {
  if (value === null || value === undefined || value === '') return '--';
  const number = Number(value);
  if (!Number.isFinite(number)) return '--';
  return `${number.toFixed(digits)}${suffix}`;
}

function decisionClass(level) {
  if (level === 'OK') return 'ok';
  if (level === 'RETRY') return 'retry';
  if (level === 'ALARM') return 'alarm';
  return 'unknown';
}

function MetricRow({ label, value, tone }) {
  return (
    <div className={`metric-row ${tone || ''}`}>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function buildManualTwinState(stage) {
  const level = 'UNKNOWN';
  const isAlarm = false;
  const isRetry = false;
  const isPass = false;
  const processStage = stage.key === 'pick' ? 'LOADING'
    : stage.key === 'lift' ? 'LIFTING'
      : stage.key === 'inspect' ? 'FLY_CAPTURE'
        : stage.key === 'solve' ? 'POSE_SOLVING'
          : isPass ? 'MATERIAL_PASSED'
            : isRetry ? 'RECAPTURE_REQUIRED'
              : isAlarm ? 'ALARM_LOCKED' : 'READY';
  const reason = isPass ? '质量与位姿满足阈值，允许放行'
    : isRetry ? '图像质量不足，降速后重新采集'
      : isAlarm ? '检测到异常，平台锁定并禁止补偿'
        : stage.label;
  return {
    process_stage: processStage,
    pose: {
      dx_mm: null,
      dy_mm: null,
      dtheta_deg: null,
      residual_before_mm: null,
      residual_after_mm: null,
      residual_improvement_percent: null,
    },
    quality: {
      q_score: null,
      template_score: null,
      geometry_score: null,
      clarity_score: null,
    },
    decision: { level, reason },
    device: {
      camera_status: stage.key === 'inspect' ? 'CAPTURING' : 'READY',
      stage_status: isAlarm ? 'LOCKED' : isPass ? 'READY' : 'WAITING',
      io_status: isAlarm ? 'ALARM' : 'OK',
      material_status: isPass ? 'OK_PASSED' : isAlarm ? 'NG_LOCKED' : isRetry ? 'RECAPTURE' : 'ON_STAGE',
    },
    fsm: { state: isAlarm ? 'ALARM_LOCKED' : isRetry ? 'RECAPTURE_REQUIRED' : isPass ? 'NORMAL' : 'RUNNING' },
    events: [{ type: processStage, timestamp: '手动', message: reason }],
  };
}

export default function App() {
  const [selectedStageKey, setSelectedStageKey] = useState('pick');
  const [analysisResult, setAnalysisResult] = useState(null);
  const [analysisSession, setAnalysisSession] = useState({ id: '', status: 'IDLE' });
  const [systemHealth, setSystemHealth] = useState(null);
  const [calibrationOpen, setCalibrationOpen] = useState(false);
  const [calibrationStatus, setCalibrationStatus] = useState('');
  const [calibrationForm, setCalibrationForm] = useState({ camera_id: 'camera_top', known_distance_mm: 10, pixel_distance: 100, image_width: 1920, image_height: 1080 });
  const [replayOpen, setReplayOpen] = useState(false);
  const [replaySessions, setReplaySessions] = useState([]);
  const [replayStatus, setReplayStatus] = useState('');
  const [selectedTrace, setSelectedTrace] = useState(null);
  const [deviceStatus, setDeviceStatus] = useState(null);
  const [devicePreflight, setDevicePreflight] = useState(null);
  const [cameraStatus, setCameraStatus] = useState(null);
  const [flyshotStatus, setFlyshotStatus] = useState(null);
  const [liveTwinState, setLiveTwinState] = useState(null);
  const [liveResultUrl, setLiveResultUrl] = useState('');
  const [deviceDrivenModel, setDeviceDrivenModel] = useState(false);
  const [rightTab, setRightTab] = useState('algorithm');
  const [manualExpanded, setManualExpanded] = useState(false);
  const [presentationMode, setPresentationMode] = useState(false);
  const [presentationStep, setPresentationStep] = useState('准备自动演示');
  const [presentationCycle, setPresentationCycle] = useState(0);
  const [presentationCase, setPresentationCase] = useState('良品流程');
  const [projectionMode, setProjectionMode] = useState('perspective');
  const [modelDisplayMode, setModelDisplayMode] = useState('normal');
  const [comparePosition, setComparePosition] = useState(50);
  const [imageViewer, setImageViewer] = useState({ open: false, phase: 'initial', mode: 'processed', zoom: 1 });
  const [analysisStatus, setAnalysisStatus] = useState('上传工位图像，运行 Mark 检测与位姿解算');
  const [currentTime, setCurrentTime] = useState(new Date());
  const uploadInputRef = useRef(null);
  const liveResultSequenceRef = useRef(0);
  const selectedStage = MANUAL_STAGES.find((stage) => stage.key === selectedStageKey) || MANUAL_STAGES[0];
  const manualTwinState = useMemo(() => buildManualTwinState(selectedStage), [selectedStage]);
  const twinState = analysisResult?.twin_state || liveTwinState || manualTwinState;
  const currentPose = selectedStage.pose;
  const activeFlowIndex = selectedStage.flowIndex;
  const level = twinState?.decision?.level || 'UNKNOWN';
  const levelClass = decisionClass(level);
  const pose = twinState?.pose || {};
  const quality = twinState?.quality || {};
  const fsm = twinState?.fsm || {};
  const execution = twinState?.execution || {};
  const imageGate = quality.image_gate || {};
  const algorithmDevice = twinState?.device || {};
  const device = deviceDrivenModel && deviceStatus ? {
    camera_status: algorithmDevice.camera_status || 'READY',
    stage_status: deviceStatus.motion_status || '--',
    io_status: deviceStatus.connected ? 'OK' : deviceStatus.alarm_code || 'OFFLINE',
    material_status: deviceStatus.twin?.process_stage || '--',
  } : algorithmDevice;
  const events = twinState?.events || [];
  const telemetry = deviceStatus?.telemetry || twinState?.telemetry || {};
  const commissioningStages = devicePreflight?.stages || {};
  const closedLoopReady = commissioningStages.closed_loop?.ready === true;
  const trace = twinState?.trace || {};
  const spatial = twinState?.spatial || {};
  const telemetrySource = telemetry?.source || 'unavailable';
  const isJanusTelemetry = telemetrySource === 'janus_readonly';
  const controllerFeedbackReady = ['controller_feedback', 'janus_readonly'].includes(telemetrySource)
    && telemetry?.connected === true
    && telemetry?.fresh !== false
    && telemetry?.complete !== false;
  const simulationFeedbackReady = telemetrySource === 'simulation';
  const telemetryAxes = Array.isArray(telemetry?.axis_order) && telemetry.axis_order.length
    ? telemetry.axis_order.slice(0, 3)
    : ['x', 'y', 'z'];
  const telemetryAxisLabels = telemetry?.metadata?.axis_labels || {};
  const linearUnit = pose.linear_unit || 'mm';
  const dxValue = pose.dx ?? pose.dx_mm;
  const dyValue = pose.dy ?? pose.dy_mm;
  const residualBefore = safeNumber(pose.residual_before ?? pose.residual_before_mm, null);
  const residualAfter = Object.prototype.hasOwnProperty.call(pose, 'residual_after') ? pose.residual_after : pose.residual_after_mm;
  const improvement = pose.residual_improvement_percent;
  const isRealPhoto = ['real_wafer', 'hikrobot_live'].includes(twinState?.source?.mode);
  const verificationPending = pose.verification_status === 'PENDING_SECOND_CAPTURE';
  const compensationCommand = pose.compensation_command;
  const calibrationVersion = twinState?.source?.calibration_version;
  const compensationReady = analysisSession.status === 'READY_FOR_COMPENSATION';
  const awaitingVerification = analysisSession.status === 'AWAITING_VERIFICATION';
  const analysisFinished = ['INITIAL_ANALYSIS_COMPLETE', 'VERIFIED_PASS', 'VERIFIED_FAIL'].includes(analysisSession.status);
  const statusLabel = level === 'OK' ? (verificationPending ? '允许补偿' : '正常放行') : level === 'RETRY' ? '降速重拍' : level === 'ALARM' ? '异常锁定' : '等待状态';
  const statusCode = level === 'OK' ? (verificationPending ? 'READY' : 'PASS') : level === 'RETRY' ? 'RECHECK' : level === 'ALARM' ? 'ALARM' : 'WAIT';
  const decisionReason = twinState?.decision?.reason || '等待算法状态流。';
  const displayStatusCode = presentationMode ? 'AUTO' : statusCode;
  const displayStatusLabel = presentationMode ? selectedStage.label : statusLabel;
  const displayStatusReason = presentationMode ? presentationStep : decisionReason;
  const residualPair = residualAfter === null || residualAfter === undefined
    ? (verificationPending ? '补偿后待复检' : level === 'UNKNOWN' ? '等待分析' : '禁止补偿')
    : `${formatNumber(residualBefore, 3, ` ${linearUnit}`)} → ${formatNumber(residualAfter, 3, ` ${linearUnit}`)}`;
  const latestEvents = events.length ? events.slice(-4) : [{ type: 'WAITING', message: '等待状态流接入' }];
  const hasVerification = ['VERIFIED_PASS', 'VERIFIED_FAIL'].includes(analysisSession.status) || ['VERIFIED', 'VERIFICATION_FAILED'].includes(pose.verification_status);
  const activeImagePhase = hasVerification ? 'verification' : 'initial';
  const initialProcessedUrl = analysisSession.id ? `/analysis-sessions/${analysisSession.id}/initial_overlay.jpg` : analysisResult?.preview;
  const verificationProcessedUrl = analysisSession.id && hasVerification ? `/analysis-sessions/${analysisSession.id}/verification_overlay.jpg` : null;
  const viewerBase = analysisSession.id ? `/analysis-sessions/${analysisSession.id}/${imageViewer.phase}` : '';
  const viewerImageUrl = imageViewer.phase === 'live'
    ? imageViewer.mode === 'original'
      ? `/api/camera/latest.jpg?v=${cameraStatus?.frame_sequence || 0}`
      : liveResultUrl
    : analysisSession.id
    ? `${viewerBase}_${imageViewer.mode === 'original' ? 'input' : 'overlay'}.jpg`
    : analysisResult?.preview || liveResultUrl;
  const summaryState = !analysisResult ? 'ready' : verificationPending ? 'pending' : hasVerification ? 'verified' : 'analyzed';
  const summaryTitle = summaryState === 'ready' ? '系统待命'
    : summaryState === 'pending' ? '补偿待复检'
      : summaryState === 'verified' ? (level === 'OK' ? '复检通过' : '复检未通过') : '初检完成';
  const summaryDetail = summaryState === 'ready'
    ? controllerFeedbackReady
      ? '模型、视觉算法与运动控制器反馈已就绪，等待实拍图像。'
      : simulationFeedbackReady
        ? '模型与视觉算法已就绪，当前使用仿真运动反馈。'
        : '模型与视觉算法已就绪，运动控制器尚未接入。'
    : summaryState === 'pending' ? '补偿指令已生成，执行后上传二次拍照结果。'
      : summaryState === 'verified' ? residualPair : decisionReason;
  const flyshotPipelineState = flyshotStatus?.pipeline?.state || flyshotStatus?.state || 'DISABLED';
  const flyshotPipelineLabels = {
    DISABLED: '位置触发未启用',
    IDLE: '触发器待命',
    WAITING_TELEMETRY: '等待有效轴位置',
    WAITING_POSITION: '等待晶圆进入拍摄位',
    COOLDOWN: '触发冷却中',
    TRIGGERING: '正在触发相机',
    WAITING_FRAME: '等待相机回帧',
    ANALYZING: '算法分析中',
    ANALYSIS_COMPLETE: '定位结果已完成',
    POSITION_LATCHED: '拍摄位已锁存',
    ERROR: '拍摄链路异常',
    TRIGGER_ERROR: '相机触发失败',
  };
  const flyshotPipelineLabel = flyshotPipelineLabels[flyshotPipelineState] || flyshotPipelineState;

  useEffect(() => {
    sendMotionCommand('pose', { pose: currentPose });
  }, [currentPose]);

  useEffect(() => {
    const timer = window.setInterval(() => setCurrentTime(new Date()), 1000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => { refreshSystemHealth(); }, []);

  useEffect(() => {
    let active = true;
    async function pollCamera() {
      try {
        const [response, flyshotResponse] = await Promise.all([
          fetch('/api/camera/status', { cache: 'no-store' }),
          fetch('/api/flyshot/status', { cache: 'no-store' }),
        ]);
        if (!response.ok) throw new Error(`camera status ${response.status}`);
        const status = await response.json();
        if (!active) return;
        setCameraStatus(status);
        if (flyshotResponse.ok) setFlyshotStatus(await flyshotResponse.json());
        const sequence = Number(status.result_sequence || 0);
        if (sequence > 0 && sequence !== liveResultSequenceRef.current) {
          liveResultSequenceRef.current = sequence;
          setLiveResultUrl(`/api/camera/result.jpg?v=${sequence}`);
          const twinResponse = await fetch('/api/twin/latest', { cache: 'no-store' });
          if (active && twinResponse.ok) setLiveTwinState(await twinResponse.json());
        }
      } catch {
        if (active) {
          setCameraStatus((previous) => previous ? { ...previous, connected: false, status: 'OFFLINE' } : null);
          setFlyshotStatus((previous) => previous ? { ...previous, ready: false } : null);
        }
      }
    }
    pollCamera();
    const timer = window.setInterval(pollCamera, 500);
    return () => { active = false; window.clearInterval(timer); };
  }, []);

  useEffect(() => {
    let active = true;
    async function pollDevice() {
      try {
        const response = await fetch('/api/device/status');
        if (active && response.ok) setDeviceStatus(await response.json());
      } catch {
        if (active) setDeviceStatus(null);
      }
    }
    pollDevice();
    const timer = window.setInterval(pollDevice, 250);
    return () => { active = false; window.clearInterval(timer); };
  }, []);

  useEffect(() => {
    let active = true;
    async function pollPreflight() {
      try {
        const response = await fetch('/api/device/preflight', { cache: 'no-store' });
        if (!response.ok) throw new Error(`device preflight ${response.status}`);
        if (active) setDevicePreflight(await response.json());
      } catch {
        if (active) setDevicePreflight(null);
      }
    }
    pollPreflight();
    const timer = window.setInterval(pollPreflight, 2000);
    return () => { active = false; window.clearInterval(timer); };
  }, []);

  useEffect(() => {
    const modelPose = deviceStatus?.twin?.model_pose;
    if (deviceDrivenModel && controllerFeedbackReady && modelPose && MANUAL_STAGES.some((stage) => stage.pose === modelPose || stage.key === modelPose)) {
      const mappedStage = MANUAL_STAGES.find((stage) => stage.key === modelPose) || MANUAL_STAGES.find((stage) => stage.pose === modelPose);
      if (mappedStage) setSelectedStageKey(mappedStage.key);
    }
  }, [controllerFeedbackReady, deviceDrivenModel, deviceStatus]);

  useEffect(() => {
    if (controllerFeedbackReady && deviceStatus?.mode === 'REAL') {
      setDeviceDrivenModel(true);
    }
  }, [controllerFeedbackReady, deviceStatus?.mode]);

  useEffect(() => {
    sendMotionCommand('telemetry', {
      telemetry,
      spatial,
      processStage: twinState?.process_stage || telemetry?.process_stage || '',
    });
  }, [spatial, telemetry, twinState?.process_stage]);

  useEffect(() => {
    sendMotionCommand('displayMode', { mode: modelDisplayMode });
  }, [modelDisplayMode]);

  useEffect(() => {
    if (presentationMode) return;
    if (level === 'ALARM' || level === 'RETRY') setRightTab('safety');
    else if (analysisResult) setRightTab('pose');
    else if (['inspect', 'solve'].includes(selectedStageKey)) setRightTab('algorithm');
  }, [analysisResult, level, presentationMode, selectedStageKey]);

  useEffect(() => {
    if (!presentationMode) return undefined;
    let cancelled = false;
    const timers = [];
    function applyDemoResult(demoCase, session, phase) {
      const stored = session?.[phase];
      if (!stored) return;
      const finalStatus = demoCase.kind === 'good' ? 'VERIFIED_PASS' : 'VERIFIED_FAIL';
      setAnalysisResult({
        ...stored,
        preview: `/analysis-sessions/${demoCase.id}/${phase}_overlay.jpg`,
        session_id: demoCase.id,
        session_status: phase === 'verification' ? finalStatus : 'READY_FOR_COMPENSATION',
      });
      setAnalysisSession({ id: demoCase.id, status: phase === 'verification' ? finalStatus : 'READY_FOR_COMPENSATION' });
      setAnalysisStatus(phase === 'verification'
        ? `固定真实样本：${demoCase.kind === 'good' ? '复检通过，允许放行' : '复检未通过，转入次品分拣'}`
        : `固定真实样本：${demoCase.label}初检定位完成`);
    }

    let cycleIndex = 0;
    function runCycle(sessions) {
      if (cancelled) return;
      const demoCase = PRESENTATION_CASES[cycleIndex % PRESENTATION_CASES.length];
      const session = sessions[demoCase.id];
      cycleIndex += 1;
      const isGood = demoCase.kind === 'good';
      const sequence = [
        { delay: 0, stage: 'pick', tab: 'algorithm', label: `上料吸取：开始${demoCase.label}` },
        { delay: 2400, stage: 'lift', tab: 'algorithm', label: '载具转运：晶圆抬起并进入飞拍路径' },
        { delay: 4800, stage: 'inspect', tab: 'algorithm', phase: 'initial', label: '飞拍检测：载入固定实拍图像并执行质量评估' },
        { delay: 8000, stage: 'solve', tab: 'pose', phase: 'initial', label: '位姿解算：根据真实图像计算中心偏差与补偿量' },
        { delay: 11200, stage: 'decision', tab: 'safety', phase: 'verification', label: isGood ? '安全判定：复检满足放行条件' : '安全判定：复检未通过，禁止进入良品区' },
        { delay: 14000, stage: demoCase.finalStage, tab: 'safety', phase: 'verification', label: isGood ? '分拣完成：晶圆进入良品区域' : '次品处理：晶圆进入次品区域并记录异常' },
      ];
      setPresentationCycle((cycle) => cycle + 1);
      setPresentationCase(demoCase.label);
      applyDemoResult(demoCase, session, 'initial');
      sequence.forEach((item) => {
        timers.push(window.setTimeout(() => {
          if (cancelled) return;
          setSelectedStageKey(item.stage);
          setRightTab(item.tab);
          setPresentationStep(item.label);
          if (item.phase) applyDemoResult(demoCase, session, item.phase);
        }, item.delay));
      });
      timers.push(window.setTimeout(() => runCycle(sessions), 18000));
    }

    Promise.all(PRESENTATION_CASES.map(async (demoCase) => {
      const response = await fetch(`/api/twin/session/${demoCase.id}`);
      if (!response.ok) throw new Error(`${demoCase.label}会话读取失败`);
      return [demoCase.id, await response.json()];
    }))
      .then((entries) => {
        if (!cancelled) runCycle(Object.fromEntries(entries));
      })
      .catch((error) => {
        if (!cancelled) setPresentationStep(`演示数据加载失败：${error.message}`);
      });
    return () => {
      cancelled = true;
      timers.forEach((timer) => window.clearTimeout(timer));
    };
  }, [presentationMode]);

  useEffect(() => {
    function syncFullscreen() {
      if (!document.fullscreenElement) setPresentationMode(false);
    }
    document.addEventListener('fullscreenchange', syncFullscreen);
    return () => document.removeEventListener('fullscreenchange', syncFullscreen);
  }, []);

  function triggerScenario(scenario) {
    sendMotionCommand(scenario.command);
    selectStage(scenario.stage);
  }

  function resetSystem() {
    sendMotionCommand('reset');
    setSelectedStageKey('pick');
    startNewAnalysis();
  }

  function selectStage(stageKey) {
    setSelectedStageKey(stageKey);
  }

  function openImageUpload() {
    uploadInputRef.current?.click();
  }

  async function analyzeSelectedImage(event) {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    const lowerName = file.name.toLowerCase();
    const supportedExtension = SUPPORTED_IMAGE_EXTENSIONS.some((extension) => lowerName.endsWith(extension));
    if (!file.type.startsWith('image/') && !supportedExtension) {
      setAnalysisStatus('请选择 PNG、JPG 或 BMP 图像文件');
      return;
    }
    if (file.size > MAX_IMAGE_UPLOAD_BYTES) {
      setAnalysisStatus('图像超过 24 MB，无法上传分析');
      return;
    }
    setAnalysisStatus(`正在分析 ${file.name} · ${(file.size / 1024 / 1024).toFixed(2)} MB...`);
    try {
      const phase = analysisSession.status === 'AWAITING_VERIFICATION' ? 'verification' : 'initial';
      const imageData = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = () => reject(new Error('image_read_failed'));
        reader.readAsDataURL(file);
      });
      const response = await fetch('/api/twin/analyze-image', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image_name: file.name, image_data: imageData, phase, session_id: analysisSession.id }),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || 'analysis_failed');
      setAnalysisResult(payload);
      setAnalysisSession({ id: payload.session_id, status: payload.session_status });
      setSelectedStageKey('solve');
      const dieFound = payload.detections?.die_found ? '晶粒已定位' : '晶粒未识别';
      const stageFound = payload.detections?.stage_found ? '平台已定位' : '平台未识别';
      setAnalysisStatus(`已完成：${dieFound}，${stageFound}，${payload.twin_state.decision.level}`);
    } catch (error) {
      setAnalysisResult(null);
      setAnalysisStatus(`分析失败：${error.message || '请确认算法服务已启动'}`);
    }
  }

  async function confirmCompensation() {
    if (!analysisSession.id) return;
    setAnalysisStatus('正在确认补偿指令...');
    try {
      const response = await fetch(`/api/twin/session/${analysisSession.id}/confirm-compensation`, { method: 'POST' });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || 'confirm_failed');
      setAnalysisSession({ id: payload.session_id, status: payload.status });
      setAnalysisStatus('补偿已确认，请上传二次拍照图片进行真实残差复检');
    } catch (error) {
      setAnalysisStatus(`确认失败：${error.message}`);
    }
  }

  function startNewAnalysis() {
    setAnalysisResult(null);
    setAnalysisSession({ id: '', status: 'IDLE' });
    setAnalysisStatus('上传工位图像，运行真实晶粒与平台定位');
    setRightTab('algorithm');
  }

  async function togglePresentationMode() {
    if (!presentationMode) {
      setPresentationStep('上料吸取：自动流程即将开始');
      setPresentationCycle(0);
      setPresentationCase('良品流程');
      setPresentationMode(true);
      try { await document.documentElement.requestFullscreen?.(); } catch { /* Fullscreen may be browser-restricted. */ }
    } else {
      setPresentationMode(false);
      if (document.fullscreenElement) await document.exitFullscreen?.();
    }
  }

  function openImageViewer(phase = activeImagePhase) {
    setImageViewer({ open: true, phase, mode: 'processed', zoom: 1 });
  }

  function sendViewCommand(view) {
    sendMotionCommand(view === 'fit' ? 'fitView' : 'view', { view });
  }

  function toggleProjection() {
    const mode = projectionMode === 'perspective' ? 'orthographic' : 'perspective';
    setProjectionMode(mode);
    sendMotionCommand('projection', { mode });
  }

  async function refreshSystemHealth() {
    try {
      const response = await fetch('/api/twin/health');
      setSystemHealth(response.ok ? await response.json() : null);
    } catch {
      setSystemHealth(null);
    }
  }

  async function openCalibration() {
    setCalibrationOpen(true);
    setCalibrationStatus('');
    try {
      const response = await fetch('/api/twin/calibration');
      const payload = await response.json();
      const current = payload.calibration;
      if (current) {
        setCalibrationForm({
          camera_id: current.camera_id || 'camera_top',
          known_distance_mm: current.known_distance_mm,
          pixel_distance: current.pixel_distance,
          image_width: current.image_width,
          image_height: current.image_height,
        });
        setCalibrationStatus(`当前 ${Number(current.mm_per_px).toFixed(6)} mm/px · ${current.version}`);
      } else if (analysisResult?.input_size) {
        setCalibrationForm((form) => ({ ...form, image_width: analysisResult.input_size.width, image_height: analysisResult.input_size.height }));
      }
    } catch {
      setCalibrationStatus('标定配置读取失败');
    }
  }

  async function saveCalibration(event) {
    event.preventDefault();
    setCalibrationStatus('正在保存标定...');
    try {
      const response = await fetch('/api/twin/calibration/pixel-scale', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(calibrationForm),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || 'calibration_failed');
      setCalibrationStatus(`已保存 ${Number(payload.calibration.mm_per_px).toFixed(6)} mm/px`);
      await refreshSystemHealth();
    } catch (error) {
      setCalibrationStatus(`保存失败：${error.message}`);
    }
  }

  async function openReplay() {
    setReplayOpen(true);
    setSelectedTrace(null);
    setReplayStatus('正在读取会话...');
    try {
      const response = await fetch('/api/twin/sessions?limit=30');
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || 'sessions_failed');
      setReplaySessions(payload.items || []);
      setReplayStatus(payload.items?.length ? '' : '暂无分析会话');
    } catch (error) {
      setReplayStatus(`读取失败：${error.message}`);
    }
  }

  async function loadReplay(sessionId, phase) {
    setReplayStatus('正在载入结果...');
    try {
      const response = await fetch(`/api/twin/session/${sessionId}`);
      const session = await response.json();
      if (!response.ok) throw new Error(session.detail || 'session_failed');
      const stored = session[phase];
      if (!stored) throw new Error('该会话没有对应阶段结果');
      setAnalysisResult({
        ...stored,
        preview: `/analysis-sessions/${sessionId}/${phase}_overlay.jpg`,
        session_id: sessionId,
        session_status: session.status,
      });
      setAnalysisSession({ id: sessionId, status: session.status });
      setAnalysisStatus(`历史回放：${phase === 'initial' ? '初检' : '复检'} · ${sessionId}`);
      setReplayOpen(false);
    } catch (error) {
      setReplayStatus(`载入失败：${error.message}`);
    }
  }

  return (
    <main className={`factory-screen twin-dashboard-screen ${presentationMode ? 'presentation-mode' : ''}`}>
      <TwinScene />
      <header className="tech-header dashboard-header">
        <div className="brand-ghost">SafeVisionTwin</div>
        <div className="title-frame">
          <i />
          <h1>固晶飞拍数字孪生与算法监控平台</h1>
          <i />
        </div>
        <div className="header-right-zone">
          <div className="header-actions">
            {SCENARIOS.map((scenario) => (
              <button className="scenario-action" key={scenario.key} onClick={() => triggerScenario(scenario)}>{scenario.label}</button>
            ))}
            <button className="reset-button" onClick={resetSystem}>安全复位</button>
            <button className="engineering-tool" onClick={openCalibration}>标定</button>
            <button className="engineering-tool" onClick={openReplay}>回放</button>
            <button className="presentation-action" onClick={togglePresentationMode}>演示</button>
            {deviceStatus?.mode && deviceStatus.mode !== 'DISABLED' && (
              <button className={deviceDrivenModel ? 'device-active' : ''} onClick={() => setDeviceDrivenModel((enabled) => !enabled)}>
                {deviceDrivenModel ? '节点驱动' : '手动模型'}
              </button>
            )}
          </div>
          <div
            className={`connection-pill ${systemHealth?.algorithm?.status === 'READY' ? 'online' : ''}`}
            title={`算法 ${systemHealth?.algorithm?.status || 'UNKNOWN'} · 模型 ${systemHealth?.models?.status || 'UNKNOWN'} · 标定 ${systemHealth?.calibration?.status || 'UNKNOWN'}`}
          >
            {systemHealth?.algorithm?.status === 'READY' ? '算法就绪' : '服务检查'} · {systemHealth?.calibration?.status === 'VALID' ? '已标定' : '未标定'}
          </div>
          <div className="clock-pill">{currentTime.toLocaleTimeString('zh-CN', { hour12: false })}</div>
        </div>
      </header>

      {presentationMode && (
        <div className="presentation-controller">
          <div><span>自动演示 · 第 {presentationCycle} 轮 · {presentationCase}</span><strong>{presentationStep}</strong></div>
          <button onClick={togglePresentationMode}>退出演示</button>
        </div>
      )}

      <div className={`status-banner ${levelClass}`}>
        <span>{displayStatusCode}</span>
        <strong>{displayStatusLabel}</strong>
        <em>{displayStatusReason}</em>
      </div>

      <div className="model-view-toolbar" aria-label="模型视图工具">
        {[
          ['normal', '正常'],
          ['xray', '透明'],
          ['detection', '检测'],
          ['trajectory', '轨迹'],
        ].map(([mode, label]) => (
          <button key={mode} className={modelDisplayMode === mode ? 'active' : ''} onClick={() => setModelDisplayMode(mode)}>{label}</button>
        ))}
        <i />
        <button title="等轴测视图" onClick={() => sendViewCommand('iso')}>ISO</button>
        <button title="正视图" onClick={() => sendViewCommand('front')}>正</button>
        <button title="俯视图" onClick={() => sendViewCommand('top')}>俯</button>
        <button title="右视图" onClick={() => sendViewCommand('right')}>侧</button>
        <button title="切换投影方式" onClick={toggleProjection}>{projectionMode === 'perspective' ? '透视' : '正交'}</button>
        <button title="适配模型到视野" onClick={() => sendViewCommand('fit')}>适配</button>
      </div>

      <aside className="model-telemetry-overlay">
        <header>
          <span>设备实时反馈</span>
          <b className={controllerFeedbackReady || simulationFeedbackReady ? 'online' : telemetry?.connected ? 'pending' : ''}>
            {isJanusTelemetry
              ? controllerFeedbackReady ? 'Janus 实时' : telemetry?.connected ? 'Janus 待数据' : 'Janus 离线'
              : telemetry?.source === 'controller_feedback' ? '控制器'
              : telemetry?.source === 'simulation' ? '仿真' : '未接入'}
          </b>
        </header>
        <div className="axis-live-grid">
          {telemetryAxes.map((axis) => {
            const actual = safeNumber(telemetry?.actual?.[axis], null);
            const commanded = safeNumber(telemetry?.commanded?.[axis], null);
            const error = safeNumber(telemetry?.following_error?.[axis], null);
            return <div key={axis}><strong>{telemetryAxisLabels[axis] || axis.toUpperCase()}</strong><span>{formatNumber(actual, 3, ' mm')}</span><em>{telemetry?.read_only ? `速度 ${formatNumber(telemetry?.velocity?.[axis], 3)}` : `指令 ${formatNumber(commanded, 3)} · 误差 ${formatNumber(error, 3)}`}</em></div>;
          })}
        </div>
        <footer>
          <span>{telemetry?.read_only ? `只读 · ${formatNumber(telemetry?.data_age_ms, 0, ' ms')}` : `真空 ${telemetry?.io?.inputs?.vacuum_pressure_ok ? '已建立' : '未建立'}`}</span>
          <span>物料 {trace?.material_id || '未绑定'}</span>
          <span className={controllerFeedbackReady ? 'trusted' : 'degraded'}>{controllerFeedbackReady ? '遥测可信' : telemetry?.missing_fields?.length ? `缺少 ${telemetry.missing_fields.length} 字段` : '遥测待确认'}</span>
        </footer>
      </aside>

      <section className="flow-panel">
        <div className="panel-title">工艺动作链</div>
        {FLOW_STEPS.map((step, index) => (
          <div key={step.key} className={`flow-step ${index < activeFlowIndex ? 'done' : ''} ${index === activeFlowIndex ? 'active' : ''} ${index > activeFlowIndex ? 'waiting' : ''}`}>
            <b>{String(index + 1).padStart(2, '0')}</b>
            <span>{step.label}</span>
            <em>{index < activeFlowIndex ? '完成' : index === activeFlowIndex ? displayStatusCode : '等待'}</em>
          </div>
        ))}
        {!deviceDrivenModel && (
          <div className={`manual-state-selector ${manualExpanded ? 'expanded' : 'collapsed'}`}>
            <button className="manual-selector-toggle" onClick={() => setManualExpanded((expanded) => !expanded)}>
              <span>手动演示</span><b>{manualExpanded ? '−' : '+'}</b>
            </button>
            {manualExpanded && (
              <div>
                {MANUAL_STAGES.map((stage) => (
                  <button
                    key={stage.key}
                    className={stage.key === selectedStageKey ? 'selected' : ''}
                    onClick={() => selectStage(stage.key)}
                  >
                    {stage.label}
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
      </section>

      <aside className="right-status-column">
        <nav className="right-status-tabs" aria-label="监控分类">
          <button className={rightTab === 'algorithm' ? 'active' : ''} onClick={() => setRightTab('algorithm')}>算法检测</button>
          <button className={rightTab === 'pose' ? 'active' : ''} onClick={() => setRightTab('pose')}>位姿补偿</button>
          <button className={rightTab === 'safety' ? 'active' : ''} onClick={() => setRightTab('safety')}>设备安全</button>
        </nav>
        {rightTab === 'algorithm' && <section className="algorithm-panel monitor-tab-panel">
          <div className="panel-title">算法监控</div>
          <div className={`camera-live-strip ${cameraStatus?.connected ? 'online' : 'offline'}`}>
            <span>{cameraStatus?.connected ? (cameraStatus?.stale ? '帧流超时' : '实时相机') : '相机未连接'}</span>
            <strong>{cameraStatus?.connected ? `${formatNumber(cameraStatus.capture_fps, 1, ' fps')} · ${cameraStatus.serial_number || '未标定序列号'}` : cameraStatus?.status || '等待服务'}</strong>
          </div>
          <div className={`flyshot-pipeline ${flyshotPipelineState.toLowerCase().replaceAll('_', '-')}`}>
            <div>
              <span>中间位自动拍摄</span>
              <strong>{flyshotPipelineLabel}</strong>
            </div>
            <div>
              <span>轴位置 / 拍摄点</span>
              <strong>
                {formatNumber(flyshotStatus?.last_sample?.position, 3)}
                {' / '}
                {formatNumber(flyshotStatus?.configuration?.position, 3)}
              </strong>
            </div>
            <em>
              {flyshotStatus?.ready
                ? `自动监测 · ${flyshotStatus?.configuration?.axis || '--'} 轴`
                : flyshotStatus?.last_error || '待相机与真实轴位置同时就绪'}
            </em>
          </div>
          <div className="analysis-upload">
            <input ref={uploadInputRef} type="file" accept=".bmp,.jpg,.jpeg,.png,image/bmp,image/jpeg,image/png" onChange={analyzeSelectedImage} />
            <div className="analysis-action-row">
              <button onClick={openImageUpload} disabled={compensationReady}>
                {awaitingVerification ? '上传复检图片' : '上传实拍图片'}
              </button>
              {compensationReady && <button className="confirm" onClick={confirmCompensation}>确认补偿</button>}
              {analysisFinished && <button className="secondary" onClick={startNewAnalysis}>新建分析</button>}
            </div>
            <span>{analysisStatus}</span>
            {analysisSession.id && <em>会话 {analysisSession.id} · {analysisSession.status}</em>}
          </div>
          {analysisResult?.preview && !liveResultUrl && (hasVerification && verificationProcessedUrl ? (
            <div className="analysis-image-compare">
              <div className="compare-stage" onClick={() => openImageViewer(activeImagePhase)}>
                <img src={initialProcessedUrl} alt="初检处理结果" />
                <div className="compare-overlay" style={{ clipPath: `inset(0 ${100 - comparePosition}% 0 0)` }}>
                  <img src={verificationProcessedUrl} alt="复检处理结果" />
                </div>
                <span className="compare-label initial">初检</span>
                <span className="compare-label verification">复检</span>
                <i style={{ left: `${comparePosition}%` }} />
              </div>
              <input aria-label="初检复检对比" type="range" min="0" max="100" value={comparePosition} onChange={(event) => setComparePosition(Number(event.target.value))} />
            </div>
          ) : (
            <button className="analysis-result-image" onClick={() => openImageViewer('initial')}>
              <span>处理结果图 · 点击查看</span>
              <img src={analysisResult.preview} alt="Mark 检测与位姿解算结果" />
            </button>
          ))}
          {liveResultUrl && (
            <button className="analysis-result-image live" onClick={() => openImageViewer('live')}>
              <span>实时处理结果 · 帧 {cameraStatus?.result_sequence || '--'}</span>
              <img src={liveResultUrl} alt="实时相机定位处理结果" />
            </button>
          )}
          <div className="quality-ring">
            <span>综合 Q</span>
            <strong>{formatNumber(quality.q_score, 3)}</strong>
          </div>
          <MetricRow label={isRealPhoto ? '晶粒填充度' : '模板匹配'} value={formatNumber(quality.template_score, 3)} />
          <MetricRow label={isRealPhoto ? '晶粒几何' : '几何评分'} value={formatNumber(quality.geometry_score, 3)} />
          <MetricRow label={isRealPhoto ? '边缘清晰度' : '清晰度'} value={formatNumber(quality.clarity_score, 3)} />
          {isRealPhoto && <MetricRow label="平台完整度" value={formatNumber(quality.stage_score, 3)} />}
          {isRealPhoto && <MetricRow label="相对偏差" value={formatNumber(quality.relative_offset_ratio, 3)} />}
          {isRealPhoto && <MetricRow label="图像质量门" value={imageGate.passed === true ? 'PASS' : imageGate.passed === false ? 'BLOCKED' : '--'} tone={imageGate.passed === true ? 'ok' : 'alarm'} />}
          {(analysisResult || cameraStatus?.processing_time_ms) && <MetricRow label="处理耗时" value={formatNumber(analysisResult?.processing_time_ms ?? cameraStatus?.processing_time_ms, 1, ' ms')} />}
          {cameraStatus?.latency?.end_to_end_p95_ms != null && <MetricRow label="端到端 P95" value={formatNumber(cameraStatus.latency.end_to_end_p95_ms, 1, ' ms')} />}
        </section>}

        {rightTab === 'pose' && <section className="pose-panel monitor-tab-panel">
          <div className="panel-title">位姿与补偿</div>
          <MetricRow label="dX" value={formatNumber(dxValue, 4, ` ${linearUnit}`)} />
          <MetricRow label="dY" value={formatNumber(dyValue, 4, ` ${linearUnit}`)} />
          <MetricRow label="dθ" value={formatNumber(pose.dtheta_deg, 4, '°')} />
          <MetricRow label="补偿前残差" value={formatNumber(residualBefore, 4, ` ${linearUnit}`)} />
          <MetricRow label="补偿后残差" value={formatNumber(residualAfter, 4, ` ${linearUnit}`)} />
          <MetricRow label="残差下降" value={formatNumber(improvement, 1, '%')} tone={levelClass} />
          <MetricRow label="坐标标定" value={calibrationVersion || '未完成'} tone={calibrationVersion ? 'ok' : 'alarm'} />
          <MetricRow label="执行阶段" value={execution.state || 'NOT_EXECUTED'} />
          {compensationCommand && (
            <div className="compensation-command">
              <span>计划补偿指令（未执行）</span>
              <strong>
                X {formatNumber(compensationCommand.dx, 2, ` ${linearUnit}`)} · Y {formatNumber(compensationCommand.dy, 2, ` ${linearUnit}`)} · θ {formatNumber(compensationCommand.dtheta_deg, 2, '°')}
              </strong>
            </div>
          )}
        </section>}

        {rightTab === 'safety' && <section className="safety-panel monitor-tab-panel">
          <div className="panel-title">安全判定</div>
          <MetricRow label="FSM" value={fsm.state || '--'} />
          <div className="divider" />
          <MetricRow label="相机" value={device.camera_status || '--'} />
          <MetricRow label="平台" value={device.stage_status || '--'} />
          <MetricRow label="IO" value={device.io_status || '--'} />
          <MetricRow label="物料" value={device.material_status || '--'} />
          <MetricRow label="命令已发送" value={execution.command_sent ? 'YES' : 'NO'} />
          <MetricRow label="控制器接受" value={execution.command_accepted ? 'YES' : 'NO'} />
          <MetricRow label="实际到位" value={execution.in_position ? 'YES' : 'NO'} />
          <div className="divider" />
          <MetricRow label="只读联调" value={commissioningStages.read_only?.ready ? 'READY' : 'BLOCKED'} tone={commissioningStages.read_only?.ready ? 'ok' : 'alarm'} />
          <MetricRow label="运动联调" value={commissioningStages.motion?.ready ? 'READY' : 'BLOCKED'} tone={commissioningStages.motion?.ready ? 'ok' : 'alarm'} />
          <MetricRow label="飞拍触发" value={commissioningStages.fly_capture?.ready ? 'READY' : 'BLOCKED'} tone={commissioningStages.fly_capture?.ready ? 'ok' : 'alarm'} />
          <MetricRow label="闭环执行" value={closedLoopReady ? 'READY' : 'BLOCKED'} tone={closedLoopReady ? 'ok' : 'alarm'} />
          <div className={`decision-card ${levelClass}`}>
            <span>判定结果</span>
            <strong>{level}</strong>
            <p>{decisionReason}</p>
          </div>
        </section>}
      </aside>

      <section className="bottom-monitor">
        <div className={`benefit-summary ${levelClass}`}>
          <span>运行摘要</span>
          <strong>{summaryTitle}</strong>
          <em>{summaryDetail}</em>
        </div>
        <div className="event-card">
          <span>最近事件</span>
          {latestEvents.map((event, index) => (
            <strong key={`${event.type}-${index}`}><i>{event.timestamp || '--:--:--'}</i>{event.message}</strong>
          ))}
        </div>
        <div className="trend-card runtime-summary">
          <span>系统状态</span>
          <MetricRow label="算法" value={systemHealth?.algorithm?.status || 'CHECKING'} />
          <MetricRow label="标定" value={systemHealth?.calibration?.status || 'UNKNOWN'} />
          <MetricRow label="设备接入" value={closedLoopReady ? '闭环就绪' : devicePreflight?.stages?.read_only?.ready ? '只读遥测就绪' : devicePreflight ? '待联调' : '检查中'} tone={closedLoopReady || devicePreflight?.stages?.read_only?.ready ? 'ok' : 'retry'} />
          <MetricRow label="会话" value={analysisSession.status || 'IDLE'} />
        </div>
      </section>

      {calibrationOpen && (
        <div className="system-modal-backdrop" onMouseDown={() => setCalibrationOpen(false)}>
          <section className="system-modal calibration-modal" onMouseDown={(event) => event.stopPropagation()}>
            <header>
              <div>
                <span>CAMERA CALIBRATION</span>
                <strong>像素当量标定</strong>
              </div>
              <button onClick={() => setCalibrationOpen(false)} aria-label="关闭">×</button>
            </header>
            <form onSubmit={saveCalibration}>
              <label>相机编号<input value={calibrationForm.camera_id} onChange={(event) => setCalibrationForm({ ...calibrationForm, camera_id: event.target.value })} /></label>
              <label>已知距离（mm）<input type="number" min="0.001" step="0.001" value={calibrationForm.known_distance_mm} onChange={(event) => setCalibrationForm({ ...calibrationForm, known_distance_mm: event.target.value })} /></label>
              <label>对应像素距离（px）<input type="number" min="1" step="0.01" value={calibrationForm.pixel_distance} onChange={(event) => setCalibrationForm({ ...calibrationForm, pixel_distance: event.target.value })} /></label>
              <label>标定图宽度<input type="number" min="64" value={calibrationForm.image_width} onChange={(event) => setCalibrationForm({ ...calibrationForm, image_width: event.target.value })} /></label>
              <label>标定图高度<input type="number" min="64" value={calibrationForm.image_height} onChange={(event) => setCalibrationForm({ ...calibrationForm, image_height: event.target.value })} /></label>
              <div className="calibration-result">
                <span>计算结果</span>
                <strong>{formatNumber(Number(calibrationForm.known_distance_mm) / Math.max(Number(calibrationForm.pixel_distance), 1), 6, ' mm/px')}</strong>
              </div>
              <p>{calibrationStatus || 'MISSING · 未保存标定配置'}</p>
              <button type="submit" className="primary">保存标定</button>
            </form>
          </section>
        </div>
      )}

      {replayOpen && (
        <div className="system-modal-backdrop" onMouseDown={() => setReplayOpen(false)}>
          <section className="system-modal replay-modal" onMouseDown={(event) => event.stopPropagation()}>
            <header>
              <div>
                <span>SESSION REPLAY</span>
                <strong>历史分析回放</strong>
              </div>
              <button onClick={() => setReplayOpen(false)} aria-label="关闭">×</button>
            </header>
            <div className="replay-list">
              {replaySessions.map((session) => (
                <article key={session.session_id}>
                  <div>
                    <strong>{session.session_id}</strong>
                    <span>{session.created_at || '--'} · {session.status}</span>
                    <em>{session.initial_image || '未命名图片'}</em>
                  </div>
                  <button onClick={() => loadReplay(session.session_id, 'initial')}>初检</button>
                  <button disabled={!session.verification_preview} onClick={() => loadReplay(session.session_id, 'verification')}>复检</button>
                  <button onClick={() => setSelectedTrace(session)}>追溯</button>
                </article>
              ))}
              {replayStatus && <p>{replayStatus}</p>}
            </div>
            {selectedTrace && (
              <div className="material-trace-detail">
                <header>
                  <div><span>物料编号</span><strong>{selectedTrace.material_id || selectedTrace.session_id}</strong></div>
                  <div><span>最终去向</span><strong>{selectedTrace.final_destination}</strong></div>
                  <div><span>关联状态</span><strong>{selectedTrace.trace_status}</strong></div>
                </header>
                <div className="trace-images">
                  <figure><img src={selectedTrace.initial_raw} alt="晶粒原始图" /><figcaption>原始图像</figcaption></figure>
                  <figure><img src={selectedTrace.verification_preview || selectedTrace.initial_preview} alt="晶粒处理图" /><figcaption>算法标注结果</figcaption></figure>
                </div>
                <div className="trace-metrics">
                  <span>dX <b>{formatNumber(selectedTrace.pose?.dx ?? selectedTrace.pose?.dx_mm, 3)}</b></span>
                  <span>dY <b>{formatNumber(selectedTrace.pose?.dy ?? selectedTrace.pose?.dy_mm, 3)}</b></span>
                  <span>dθ <b>{formatNumber(selectedTrace.pose?.dtheta_deg, 3, '°')}</b></span>
                  <span>轨迹点 <b>{selectedTrace.trajectory?.length || 0}</b></span>
                </div>
                <p>{selectedTrace.decision_reason || '该历史会话未记录判定原因。'}</p>
              </div>
            )}
          </section>
        </div>
      )}

      {imageViewer.open && (
        <div className="image-viewer-backdrop" onMouseDown={() => setImageViewer((viewer) => ({ ...viewer, open: false }))}>
          <section className="image-viewer" onMouseDown={(event) => event.stopPropagation()}>
            <header>
              <strong>算法处理结果</strong>
              <div>
                {hasVerification && <button className={imageViewer.phase === 'initial' ? 'active' : ''} onClick={() => setImageViewer((viewer) => ({ ...viewer, phase: 'initial' }))}>初检</button>}
                {hasVerification && <button className={imageViewer.phase === 'verification' ? 'active' : ''} onClick={() => setImageViewer((viewer) => ({ ...viewer, phase: 'verification' }))}>复检</button>}
                <button className={imageViewer.mode === 'original' ? 'active' : ''} onClick={() => setImageViewer((viewer) => ({ ...viewer, mode: 'original' }))}>原图</button>
                <button className={imageViewer.mode === 'processed' ? 'active' : ''} onClick={() => setImageViewer((viewer) => ({ ...viewer, mode: 'processed' }))}>处理图</button>
                <button onClick={() => setImageViewer((viewer) => ({ ...viewer, zoom: Math.max(0.25, viewer.zoom - 0.25) }))}>−</button>
                <span>{Math.round(imageViewer.zoom * 100)}%</span>
                <button onClick={() => setImageViewer((viewer) => ({ ...viewer, zoom: Math.min(6, viewer.zoom + 0.25) }))}>+</button>
                <button aria-label="关闭" onClick={() => setImageViewer((viewer) => ({ ...viewer, open: false }))}>×</button>
              </div>
            </header>
            <div className="image-viewer-canvas">
              <img src={viewerImageUrl} alt="算法分析大图" style={{ transform: `scale(${imageViewer.zoom})` }} />
            </div>
          </section>
        </div>
      )}

    </main>
  );
}
