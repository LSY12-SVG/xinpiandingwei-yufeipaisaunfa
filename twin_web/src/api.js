const POLL_MS = 1000;

export async function fetchLatestTwinState() {
  const response = await fetch('/api/twin/latest', { cache: 'no-store' });
  if (!response.ok) {
    throw new Error(`latest request failed: ${response.status}`);
  }
  return response.json();
}

export async function fetchTwinHistory(limit = 80) {
  const response = await fetch(`/api/twin/history?limit=${limit}`, { cache: 'no-store' });
  if (!response.ok) {
    throw new Error(`history request failed: ${response.status}`);
  }
  return response.json();
}

export async function fetchTwinTopology() {
  const response = await fetch('/api/twin/topology', { cache: 'no-store' });
  if (!response.ok) {
    throw new Error(`topology request failed: ${response.status}`);
  }
  return response.json();
}

export async function requestReset() {
  const response = await fetch('/api/twin/control/reset', { method: 'POST' });
  if (!response.ok) {
    throw new Error(`reset request failed: ${response.status}`);
  }
  return response.json();
}

export async function requestScenario(scenario) {
  const response = await fetch(`/api/twin/control/scenario/${scenario}`, { method: 'POST' });
  if (!response.ok) {
    throw new Error(`scenario request failed: ${response.status}`);
  }
  return response.json();
}

export function connectTwinSocket(onState, onStatus) {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const socket = new WebSocket(`${protocol}//${window.location.host}/ws`);
  socket.onopen = () => onStatus('ws');
  socket.onmessage = (event) => {
    try {
      onState(JSON.parse(event.data));
    } catch (error) {
      console.error(error);
    }
  };
  socket.onerror = () => onStatus('polling');
  socket.onclose = () => onStatus('polling');
  return socket;
}

export function startPolling(onState, onStatus) {
  let closed = false;
  async function poll() {
    if (closed) return;
    try {
      const state = await fetchLatestTwinState();
      onState(state);
      onStatus('polling');
    } catch (error) {
      onStatus('offline');
    } finally {
      if (!closed) window.setTimeout(poll, POLL_MS);
    }
  }
  poll();
  return () => {
    closed = true;
  };
}
