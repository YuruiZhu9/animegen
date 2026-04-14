/**
 * AnimeGen Web UI — API 交互逻辑
 */

const API_BASE = '/api/v1';
const WORKFLOW_BASE = '/workflow';
let _apiKey = localStorage.getItem('animegen_api_key') || '';
let _models = [];
let _loras = [];
let _workflows = [];
let _galleryPage = 1;

// ─── 初始化 ───────────────────────────────────────────────

document.addEventListener('DOMContentLoaded', () => {
  initTabs();
  checkSystemStatus();
  loadModels();
  loadLoras();
  loadWorkflows();
  loadGallery();
});

// ─── Tab 切换 ─────────────────────────────────────────────

function initTabs() {
  document.querySelectorAll('.nav-tab').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.nav-tab').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add('active');
    });
  });
}

// ─── API 请求封装 ─────────────────────────────────────────

async function apiFetch(path, options = {}) {
  const headers = { 'Content-Type': 'application/json' };
  if (_apiKey) {
    // 生成 bearer token（直接用 key 的 SHA256）
    const token = await sha256(_apiKey);
    headers['Authorization'] = `Bearer ${token}`;
  }
  const res = await fetch(API_BASE + path, { ...options, headers });
  if (res.status === 401) {
    alert('认证失败，请检查 API Key 设置');
    return null;
  }
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail?.message || `HTTP ${res.status}`);
  }
  return res.json();
}

async function sha256(str) {
  const buf = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(str));
  return Array.from(new Uint8Array(buf)).map(b => b.toString(16).padStart(2, '0')).join('');
}

// ─── 生成 ─────────────────────────────────────────────────

async function generate() {
  const btn = document.getElementById('btnGenerate');
  btn.disabled = true;
  btn.textContent = '生成中...';

  const payload = {
    prompt: document.getElementById('prompt').value,
    negative_prompt: document.getElementById('negativePrompt').value,
    steps: parseInt(document.getElementById('steps').value),
    cfg_scale: parseFloat(document.getElementById('cfgScale').value),
    seed: parseInt(document.getElementById('seed').value),
    sampler_name: document.getElementById('sampler').value,
    width: parseInt(document.getElementById('width').value),
    height: parseInt(document.getElementById('height').value),
    model_name: document.getElementById('modelSelect').value || undefined,
    lora_name: document.getElementById('loraSelect').value || undefined,
  };

  try {
    const result = await apiFetch('/generate/txt2img', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
    if (!result) return;

    const imgData = result.images?.[0];
    if (imgData) {
      document.getElementById('resultImage').src = `data:image/png;base64,${imgData}`;
      document.getElementById('resultSeed').textContent = `Seed: ${result.parameters?.seed ?? -1}`;
      document.getElementById('generateResult').style.display = 'block';
    }
  } catch (e) {
    alert('生成失败: ' + e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = '生成图片';
  }
}

async function translatePrompt() {
  const prompt = document.getElementById('prompt').value;
  if (!prompt.trim()) return;

  try {
    const result = await apiFetch('/llm/translate', {
      method: 'POST',
      body: JSON.stringify({ text: prompt }),
    });
    if (!result || !result.positive) return;
    document.getElementById('prompt').value = result.positive;
    if (result.negative) {
      document.getElementById('negativePrompt').value = result.negative;
    }
  } catch (e) {
    alert('翻译失败: ' + e.message);
  }
}

async function saveToGallery() {
  alert('画廊保存功能已集成到生成流程');
}

// ─── 画廊 ─────────────────────────────────────────────────

async function loadGallery(page = 1) {
  _galleryPage = page;
  const query = document.getElementById('gallerySearch')?.value || '';

  try {
    const params = new URLSearchParams({ page, page_size: 20 });
    if (query) params.set('search_query', query);

    const result = await apiFetch(`/gallery/images?${params}`);
    if (!result) return;

    renderGallery(result.images || [], result.total || 0);
    renderPagination(result.total, result.page_size);
    renderGalleryStats();
  } catch (e) {
    document.getElementById('galleryGrid').innerHTML = `<p class="loading">加载失败: ${e.message}</p>`;
  }
}

function renderGallery(images, total) {
  const grid = document.getElementById('galleryGrid');
  if (!images.length) {
    grid.innerHTML = '<p class="loading">暂无图片</p>';
    return;
  }

  grid.innerHTML = images.map(img => `
    <div class="gallery-item" onclick="showImageDetail('${img.id}')">
      <img src="${img.thumbnail_path || img.image_path || ''}" alt=""
           onerror="this.src='data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 100 100%22><rect fill=%22%23242836%22 width=%22100%22 height=%22100%22/><text x=%2250%22 y=%2255%22 text-anchor=%22middle%22 fill=%22%238b90a0%22 font-size=%2212%22>No Image</text></svg>'">
      <div class="gallery-item-info">
        <span>⭐ ${img.rating || '-'}</span>
        <span>${img.tags?.slice(0, 3).join(', ') || ''}</span>
      </div>
    </div>
  `).join('');
}

function renderGalleryStats() {
  apiFetch('/gallery/stats').then(result => {
    if (!result) return;
    document.getElementById('galleryStats').innerHTML = `
      <span>总计: <b>${result.total_generations}</b></span>
      <span>完成: <b>${result.completed_generations}</b></span>
      <span>收藏: <b>${result.total_favorites}</b></span>
      <span>平均评分: <b>${(result.average_rating || 0).toFixed(1)}</b></span>
    `;
  });
}

function renderPagination(total, pageSize) {
  const totalPages = Math.ceil(total / pageSize);
  const pager = document.getElementById('galleryPagination');
  if (totalPages <= 1) { pager.innerHTML = ''; return; }

  let html = '';
  for (let i = 1; i <= totalPages; i++) {
    html += `<button class="${i === _galleryPage ? 'active' : ''}" onclick="loadGallery(${i})">${i}</button>`;
  }
  pager.innerHTML = html;
}

async function showFavorites() {
  try {
    const result = await apiFetch('/gallery/favorites');
    if (!result) return;
    renderGallery(result.images || [], result.total || 0);
    document.getElementById('galleryPagination').innerHTML = '';
  } catch (e) {
    alert('加载失败: ' + e.message);
  }
}

function showImageDetail(id) {
  // 简单实现：打开新标签页
  window.open(`/static/index.html?image_id=${id}`, '_blank');
}

// ─── 模型 & LoRA ──────────────────────────────────────────

async function loadModels() {
  try {
    const result = await apiFetch('/models/list');
    if (!result || !result.models) return;
    _models = result.models;
    const sel = document.getElementById('modelSelect');
    sel.innerHTML = '<option value="">默认模型</option>' +
      _models.map(m => `<option value="${m.name}">${m.name}</option>`).join('');
  } catch (e) {
    console.warn('加载模型失败:', e.message);
  }
}

async function loadLoras() {
  try {
    const result = await apiFetch('/lora/list');
    if (!result || !result.loras) return;
    _loras = result.loras;
    const sel = document.getElementById('loraSelect');
    sel.innerHTML = '<option value="">不使用</option>' +
      _loras.map(l => `<option value="${l.name}">${l.name}</option>`).join('');
  } catch (e) {
    console.warn('加载 LoRA 失败:', e.message);
  }
}

// ─── 工作流 ──────────────────────────────────────────────

async function loadWorkflows() {
  try {
    const result = await apiFetch('/workflow/list');
    if (!result || !result.workflows) return;
    _workflows = result.workflows;
    const sel = document.getElementById('workflowSelect');
    sel.innerHTML = '<option value="">选择工作流</option>' +
      _workflows.map(w => `<option value="${w.id}">${w.name}</option>`).join('');
  } catch (e) {
    console.warn('加载工作流失败:', e.message);
  }
}

function loadWorkflowParams() {
  const wf = _workflows.find(w => w.id === document.getElementById('workflowSelect').value);
  const container = document.getElementById('workflowParams');
  if (!wf) { container.innerHTML = ''; return; }

  let html = '<p style="margin-bottom:12px;color:var(--text-secondary)">' + (wf.description || '') + '</p>';
  if (wf.parameters) {
    for (const [key, val] of Object.entries(wf.parameters)) {
      html += `
        <div class="form-group">
          <label for="wf_param_${key}">${key}</label>
          <input type="text" id="wf_param_${key}" value="${val}" data-param="${key}">
        </div>
      `;
    }
  }
  container.innerHTML = html;
}

async function executeWorkflow() {
  const wfId = document.getElementById('workflowSelect').value;
  if (!wfId) { alert('请先选择工作流'); return; }

  const params = {};
  document.querySelectorAll('[data-param]').forEach(inp => {
    params[inp.dataset.param] = inp.value;
  });

  const btn = document.getElementById('btnExecuteWorkflow');
  btn.disabled = true;
  btn.textContent = '执行中...';

  try {
    const result = await apiFetch('/workflow/execute', {
      method: 'POST',
      body: JSON.stringify({ workflow_id: wfId, parameters: params }),
    });
    if (!result) return;

    document.getElementById('workflowResult').style.display = 'block';
    document.getElementById('workflowResultContent').innerHTML = `
      <p>任务 ID: <b>${result.task_id}</b></p>
      <p>状态: <b>${result.status}</b></p>
    `;
  } catch (e) {
    alert('执行失败: ' + e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = '执行工作流';
  }
}

// ─── 系统状态 ─────────────────────────────────────────────

async function checkSystemStatus() {
  // 先检查 API 认证状态
  try {
    const res = await fetch(`${API_BASE}/auth/status`);
    if (res.ok) {
      const data = await res.json();
      if (!data.auth_enabled) {
        document.getElementById('statusDot').className = 'status-dot online';
        document.getElementById('statusText').textContent = '已连接';
      }
    }
  } catch (e) {}

  // 检查 SD WebUI
  fetch('http://127.0.0.1:7860/sdapi/v1/sd-models')
    .then(r => { document.getElementById('sdStatus').className = 'status-dot online'; })
    .catch(() => { document.getElementById('sdStatus').className = 'status-dot offline'; });

  // 检查系统状态
  try {
    const result = await apiFetch('/system/status');
    if (result) {
      document.getElementById('statusDot').className = 'status-dot online';
      document.getElementById('statusText').textContent = '已连接';

      // VRAM 信息
      const vram = result.vram;
      if (vram) {
        document.getElementById('vramInfo').textContent =
          `已用 ${vram.used_gb?.toFixed(1) || 0}G / 总计 ${vram.total_gb?.toFixed(1) || 0}G`;
      }
    }
  } catch (e) {
    document.getElementById('statusDot').className = 'status-dot offline';
    document.getElementById('statusText').textContent = '未连接';
  }
}

// ─── 设置 ─────────────────────────────────────────────────

function saveApiKey() {
  const key = document.getElementById('apiKeyInput').value.trim();
  if (!key) { alert('请输入 API Key'); return; }
  localStorage.setItem('animegen_api_key', key);
  _apiKey = key;
  alert('API Key 已保存');
}
