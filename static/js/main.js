/* ════════════════════════════════════════════
   BreastAI Diagnostics — Main JavaScript
   ════════════════════════════════════════════ */

'use strict';

// ─── DOM References ──────────────────────────
const dropZone       = document.getElementById('dropZone');
const fileInput      = document.getElementById('fileInput');
const browseBtn      = document.getElementById('browseBtn');
const uploadIdle     = document.getElementById('uploadIdle');
const uploadPreview  = document.getElementById('uploadPreview');
const previewImg     = document.getElementById('previewImg');
const previewFilename= document.getElementById('previewFilename');
const previewSize    = document.getElementById('previewSize');
const removeImgBtn   = document.getElementById('removeImg');
const analyzeBtn     = document.getElementById('analyzeBtn');
const analyzeBtnText = document.getElementById('analyzeBtnText');

const loadingOverlay = document.getElementById('loadingOverlay');
const loadingMsg     = document.getElementById('loadingMsg');

const resultsSection = document.getElementById('results-section');
const dietSection    = document.getElementById('diet-section');
const demoBanner     = document.getElementById('demoBanner');

const confidencePercent  = document.getElementById('confidencePercent');
const ringFill           = document.getElementById('ringFill');
const classificationBadge= document.getElementById('classificationBadge');
const classificationSub  = document.getElementById('classificationSub');
const probabilityBars    = document.getElementById('probabilityBars');

const stageCard = document.getElementById('stageCard');
const stageBadge= document.getElementById('stageBadge');
const stageBars = document.getElementById('stageBars');

const resultImg         = document.getElementById('resultImg');
const resultImgOverlay  = document.getElementById('resultImgOverlay');
const newAnalysisBtn    = document.getElementById('newAnalysisBtn');
const shareDietBtn      = document.getElementById('shareDietBtn');

// Diet UI
const dietOverview  = document.getElementById('dietOverview');
const dietStageBadge= document.getElementById('dietStageBadge');
const dietTheme     = document.getElementById('dietTheme');
const dietDesc      = document.getElementById('dietDesc');
const dietAvoid     = document.getElementById('dietAvoid');
const dietHydration = document.getElementById('dietHydration');
const mealsGrid     = document.getElementById('mealsGrid');
const suppList      = document.getElementById('suppList');
const dietIntro     = document.getElementById('dietIntro');

// ─── State ───────────────────────────────────
let currentFile = null;
let lastResult  = null;

// Stage colors
const STAGE_COLORS = {
  'Stage I':   { bg: 'rgba(52,211,153,0.15)',  border: 'rgba(52,211,153,0.4)',  text: '#34d399',  fill: '#34d399' },
  'Stage II':  { bg: 'rgba(251,191,36,0.15)',  border: 'rgba(251,191,36,0.4)',  text: '#fbbf24',  fill: '#fbbf24' },
  'Stage III': { bg: 'rgba(249,115,22,0.15)',  border: 'rgba(249,115,22,0.4)',  text: '#fb923c',  fill: '#fb923c' },
  'Stage IV':  { bg: 'rgba(248,113,113,0.15)', border: 'rgba(248,113,113,0.4)', text: '#f87171',  fill: '#f87171' },
};
const STAGE_NAMES = ['Stage I', 'Stage II', 'Stage III', 'Stage IV'];
const MEAL_ICONS  = { breakfast: '🌅', lunch: '☀️', dinner: '🌙', snacks: '🍎' };
const MEAL_COLORS = [
  { bg: 'rgba(129,140,248,0.12)', icon: '#818cf8' },
  { bg: 'rgba(244,114,182,0.12)', icon: '#f472b6' },
  { bg: 'rgba(52,211,153,0.12)',  icon: '#34d399' },
  { bg: 'rgba(251,191,36,0.12)', icon: '#fbbf24' }
];

// ─── File Handling ───────────────────────────
browseBtn.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) loadFile(fileInput.files[0]);
});

// Drag-and-drop
dropZone.addEventListener('dragover', e => {
  e.preventDefault();
  dropZone.classList.add('dragover');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('dragover');
  if (e.dataTransfer.files[0]) loadFile(e.dataTransfer.files[0]);
});
dropZone.addEventListener('click', e => {
  if (e.target === dropZone || e.target === uploadIdle) fileInput.click();
});

function loadFile(file) {
  const allowedTypes = ['image/png','image/jpeg','image/bmp','image/tiff'];
  if (!allowedTypes.includes(file.type) && !file.name.match(/\.(png|jpg|jpeg|bmp|tiff|tif)$/i)) {
    showToast('Unsupported file type. Please upload a PNG, JPG, or BMP image.', 'error');
    return;
  }
  if (file.size > 16 * 1024 * 1024) {
    showToast('File too large. Maximum size is 16 MB.', 'error');
    return;
  }

  currentFile = file;
  const reader = new FileReader();
  reader.onload = e => {
    previewImg.src       = e.target.result;
    previewFilename.textContent = file.name;
    previewSize.textContent     = formatBytes(file.size);
    uploadIdle.style.display    = 'none';
    uploadPreview.style.display = 'flex';
    analyzeBtn.disabled         = false;
    dropZone.style.cursor       = 'default';
  };
  reader.readAsDataURL(file);
}

removeImgBtn.addEventListener('click', resetUpload);

function resetUpload() {
  currentFile                  = null;
  fileInput.value              = '';
  previewImg.src               = '';
  uploadPreview.style.display  = 'none';
  uploadIdle.style.display     = 'block';
  analyzeBtn.disabled          = true;
  dropZone.style.cursor        = 'pointer';
}

// ─── Analysis ────────────────────────────────
analyzeBtn.addEventListener('click', runAnalysis);

async function runAnalysis() {
  if (!currentFile) return;

  showLoading();

  const formData = new FormData();
  formData.append('image', currentFile);

  try {
    // Simulate step progress
    await tickStep(1, 800,  'Preprocessing image...');
    await tickStep(2, 1200, 'Running binary classification...');

    const response = await fetch('/predict', { method: 'POST', body: formData });

    await tickStep(3, 600, 'Predicting cancer stage...');

    if (!response.ok) {
      const contentType = response.headers.get("content-type");
      if (contentType && contentType.indexOf("application/json") !== -1) {
        const err = await response.json();
        throw new Error(err.error || 'Server error');
      } else {
        throw new Error('Server crashed or returned an invalid response (e.g., out of memory on host).');
      }
    }

    const result = await response.json();
    lastResult = result;

    await tickStep(4, 400, 'Generating diet plan...');

    hideLoading();
    renderResults(result);

  } catch (err) {
    hideLoading();
    showToast(`Analysis failed: ${err.message}`, 'error');
    console.error(err);
  }
}

// Step animation helpers
async function tickStep(n, delay, msg) {
  document.querySelectorAll('.loading-step').forEach((el, i) => {
    if (i + 1 < n)  el.classList.add('done'), el.classList.remove('active');
    if (i + 1 === n) el.classList.add('active'), el.classList.remove('done');
    if (i + 1 > n)  el.classList.remove('active','done');
  });
  loadingMsg.textContent = msg;
  await sleep(delay);
}
const sleep = ms => new Promise(r => setTimeout(r, ms));

// ─── Loading ─────────────────────────────────
function showLoading() {
  loadingOverlay.style.display = 'flex';
  analyzeBtn.disabled = true;
  analyzeBtnText.textContent = 'Analyzing...';
  document.querySelectorAll('.loading-step').forEach(el => el.classList.remove('active','done'));
  document.getElementById('step1').classList.add('active');
}
function hideLoading() {
  loadingOverlay.style.display = 'none';
  analyzeBtn.disabled = false;
  analyzeBtnText.textContent = 'Analyze Image';
}

// ─── Render Results ───────────────────────────
function renderResults(r) {
  // Demo mode banner
  demoBanner.style.display = r.demo_mode ? 'flex' : 'none';

  // ── Classification card
  const isMalignant = r.is_malignant;
  const conf        = r.confidence;

  classificationBadge.textContent = r.classification;
  classificationBadge.className   = `classification-badge ${isMalignant ? 'badge-malignant' : 'badge-benign'}`;

  classificationSub.textContent = isMalignant
    ? '⚠️ Malignant tissue detected. Stage analysis performed below.'
    : '✅ Tissue appears benign. Regular monitoring recommended.';

  confidencePercent.textContent = conf.toFixed(1) + '%';
  confidencePercent.style.color = isMalignant ? '#f87171' : '#34d399';

  // Animate ring
  const circumference = 2 * Math.PI * 52;
  const offset = circumference * (1 - conf / 100);
  ringFill.style.stroke = isMalignant ? '#f87171' : '#34d399';
  setTimeout(() => ringFill.style.strokeDashoffset = offset, 100);

  // Probability bars
  const benignProb    = isMalignant ? 100 - conf : conf;
  const malignantProb = isMalignant ? conf : 100 - conf;

  probabilityBars.innerHTML = `
    ${probBar('Benign',    benignProb,    '#34d399')}
    ${probBar('Malignant', malignantProb, '#f87171')}
  `;
  setTimeout(() => {
    probabilityBars.querySelectorAll('.prob-bar-fill').forEach(el => {
      el.style.width = el.dataset.width;
    });
  }, 200);

  // ── Stage card
  if (isMalignant && r.stage) {
    stageCard.style.display = 'block';
    const sc   = STAGE_COLORS[r.stage] || STAGE_COLORS['Stage II'];
    stageBadge.textContent = r.stage;
    stageBadge.style.cssText = `
      background: ${sc.bg};
      border-color: ${sc.border};
      color: ${sc.text};
    `;

    // Stage probability bars
    const probs = r.all_stage_probs || [0, 100, 0, 0];
    const numClasses = probs.length;
    const stageLabels = STAGE_NAMES.slice(0, numClasses);

    stageBars.innerHTML = stageLabels.map((name, i) => stageProbBar(name, probs[i] || 0, sc.fill)).join('');
    setTimeout(() => {
      stageBars.querySelectorAll('.stage-bar-fill').forEach(el => {
        el.style.width = el.dataset.width;
      });
    }, 300);
  } else {
    stageCard.style.display = 'none';
  }

  // ── Image preview
  resultImg.src = r.image_path || previewImg.src;
  resultImgOverlay.textContent = `${r.classification}${r.stage ? ' · ' + r.stage : ''} · Confidence: ${conf.toFixed(1)}%`;

  // Show sections
  resultsSection.style.display = 'block';
  scrollToSection('results-section');

  // ── Diet section (only for malignant)
  if (isMalignant && r.diet) {
    renderDiet(r.diet, r.stage);
    dietSection.style.display = 'block';

    // Micro-delay then scroll
    setTimeout(() => scrollToSection('diet-section'), 800);
  } else {
    dietSection.style.display = 'none';
  }
}

// ─── Render Diet ──────────────────────────────
function renderDiet(diet, stage) {
  const sc = STAGE_COLORS[stage] || STAGE_COLORS['Stage II'];

  dietIntro.textContent = `Based on the predicted ${stage}, the following personalized diet plan aims to support treatment, immunity, and recovery.`;

  // Overview
  dietStageBadge.textContent = diet.stage;
  dietStageBadge.style.cssText = `background: ${sc.bg}; border-color: ${sc.border}; color: ${sc.text};`;
  dietTheme.textContent = diet.theme;
  dietDesc.textContent  = diet.description;

  // Avoid foods
  const avoidItems = diet.avoid || [];
  dietAvoid.innerHTML = `
    <span class="avoid-label"><i class="fas fa-ban"></i> Avoid:</span>
    ${avoidItems.map(a => `<span class="avoid-tag">${a}</span>`).join('')}
  `;

  // Hydration
  dietHydration.innerHTML = `
    <i class="fas fa-droplet"></i>
    <span>${diet.hydration}</span>
  `;

  // Meal cards
  const meals = [
    { key: 'breakfast', label: 'Breakfast', icon: '🌅', colorIdx: 0 },
    { key: 'lunch',     label: 'Lunch',     icon: '☀️', colorIdx: 1 },
    { key: 'dinner',    label: 'Dinner',    icon: '🌙', colorIdx: 2 },
  ];

  mealsGrid.innerHTML = meals.map((m, i) => {
    const meal = diet[m.key];
    if (!meal) return '';
    const mColor = MEAL_COLORS[m.colorIdx];
    const items = meal.items || [];
    return `
      <div class="meal-card" style="animation-delay: ${i * 0.08}s">
        <div class="meal-icon" style="background: ${mColor.bg}; color: ${mColor.icon}">
          ${m.icon}
        </div>
        <div class="meal-title">${m.label}</div>
        <div class="meal-subtitle">${meal.title || ''}</div>
        <div class="meal-items">
          ${items.map(item => `<div class="meal-item">${item}</div>`).join('')}
        </div>
      </div>
    `;
  }).join('') + (() => {
    // Snacks card
    const snacks = diet.snacks || [];
    const mColor = MEAL_COLORS[3];
    return `
      <div class="meal-card" style="animation-delay: 0.24s">
        <div class="meal-icon" style="background: ${mColor.bg}; color: ${mColor.icon}">🍎</div>
        <div class="meal-title">Snacks</div>
        <div class="meal-subtitle">Healthy Snack Options</div>
        <div class="snack-chips">
          ${snacks.map(s => `<span class="snack-chip">${s}</span>`).join('')}
        </div>
      </div>
    `;
  })();

  // Supplements
  const supplements = diet.supplements || [];
  suppList.innerHTML = supplements.map(s =>
    `<div class="supp-item"><i class="fas fa-plus"></i>${s}</div>`
  ).join('');
}

// ─── Helper bar builders ──────────────────────
function probBar(label, pct, color) {
  return `
    <div class="prob-bar-row">
      <span class="prob-bar-label">${label}</span>
      <div class="prob-bar-track">
        <div class="prob-bar-fill" data-width="${pct.toFixed(1)}%" style="width:0%; background:${color}"></div>
      </div>
      <span class="prob-bar-val">${pct.toFixed(1)}%</span>
    </div>
  `;
}

function stageProbBar(label, pct, color) {
  return `
    <div class="stage-bar-row">
      <span class="stage-bar-label">${label}</span>
      <div class="stage-bar-track">
        <div class="stage-bar-fill" data-width="${pct.toFixed(1)}%" style="width:0%; background:${color}"></div>
      </div>
      <span class="stage-bar-val">${pct.toFixed(1)}%</span>
    </div>
  `;
}

// ─── UI Utilities ─────────────────────────────
newAnalysisBtn.addEventListener('click', () => {
  resultsSection.style.display = 'none';
  dietSection.style.display    = 'none';
  resetUpload();
  scrollToSection('upload-section');
});

shareDietBtn?.addEventListener('click', () => {
  if (!lastResult || !lastResult.diet) return;
  const d = lastResult.diet;
  const text = [
    `BreastAI Diet Plan — ${d.stage}`,
    `Theme: ${d.theme}`,
    '',
    `Breakfast: ${d.breakfast.items.slice(0,2).join(', ')}`,
    `Lunch:     ${d.lunch.items.slice(0,2).join(', ')}`,
    `Dinner:    ${d.dinner.items.slice(0,2).join(', ')}`,
    '',
    `Hydration: ${d.hydration}`,
    '',
    '⚠️ This is an AI-assisted recommendation. Consult your doctor.'
  ].join('\n');

  navigator.clipboard.writeText(text).then(() => showToast('Diet summary copied to clipboard!', 'success'));
});

function scrollToSection(id) {
  const el = document.getElementById(id);
  if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function formatBytes(bytes) {
  if (bytes < 1024)       return bytes + ' B';
  if (bytes < 1024*1024)  return (bytes/1024).toFixed(1) + ' KB';
  return (bytes/1024/1024).toFixed(1) + ' MB';
}

// ─── Toast Notifications ──────────────────────
function showToast(message, type = 'info') {
  const existing = document.querySelector('.toast');
  if (existing) existing.remove();

  const toast = document.createElement('div');
  toast.className = `toast toast-${type}`;
  toast.style.cssText = `
    position: fixed; bottom: 28px; right: 28px;
    padding: 14px 22px; border-radius: 12px;
    font-size: 14px; font-weight: 500;
    z-index: 999; max-width: 380px;
    display: flex; align-items: flex-start; gap: 10px;
    animation: toastIn 0.4s ease;
    backdrop-filter: blur(20px);
    ${type === 'error'   ? 'background: rgba(248,113,113,0.15); border: 1px solid rgba(248,113,113,0.4); color: #fca5a5;' : ''}
    ${type === 'success' ? 'background: rgba(52,211,153,0.15); border: 1px solid rgba(52,211,153,0.4); color: #6ee7b7;' : ''}
    ${type === 'info'    ? 'background: rgba(129,140,248,0.15); border: 1px solid rgba(129,140,248,0.4); color: #a5b4fc;' : ''}
  `;
  toast.innerHTML = `
    <span>${type === 'error' ? '⚠️' : type === 'success' ? '✅' : 'ℹ️'}</span>
    <span>${message}</span>
  `;
  document.body.appendChild(toast);

  const style = document.createElement('style');
  style.textContent = `@keyframes toastIn { from { opacity:0; transform: translateY(10px); } to { opacity:1; transform: none; } }`;
  document.head.appendChild(style);

  setTimeout(() => { toast.style.opacity = '0'; toast.style.transition = '0.4s'; setTimeout(() => toast.remove(), 400); }, 4000);
}

// ─── Intersection Observer for scroll animations ─
const observer = new IntersectionObserver(entries => {
  entries.forEach(e => { if (e.isIntersecting) e.target.classList.add('visible'); });
}, { threshold: 0.1 });

document.querySelectorAll('.fade-in-up').forEach(el => observer.observe(el));

// ─── Nav pill active state ────────────────────
document.querySelectorAll('.nav-pill').forEach(pill => {
  pill.addEventListener('click', () => {
    document.querySelectorAll('.nav-pill').forEach(p => p.classList.remove('active'));
    pill.classList.add('active');
  });
});

// ─── Health check on load ─────────────────────
window.addEventListener('DOMContentLoaded', async () => {
  try {
    const res    = await fetch('/health');
    const status = await res.json();
    if (!status.binary_model_ready) {
      showToast('Models not trained yet. Running in demo mode. Execute python train.py to train.', 'info');
    }
  } catch (_) {}
});
