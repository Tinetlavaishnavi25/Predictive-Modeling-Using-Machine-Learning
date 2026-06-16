// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  GLOBALS
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
let trained = false;
let metricsData = [];
let bestModel = null;

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  LOAD DATASET
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
async function loadDataset() {
    try {
        const res = await fetch('/api/dataset');
        const data = await res.json();
        if (data.status === 'ok') {
            const rows = data.data;
            const tbody = document.getElementById('datasetBody');
            tbody.innerHTML = rows.map((r, i) =>
                `<tr>
                        <td>${i + 1}</td>
                        <td>${r[0].toFixed(1)}</td>
                        <td>${r[1].toFixed(1)}</td>
                        <td>${r[2].toFixed(1)}</td>
                        <td>${r[3].toFixed(1)}</td>
                        <td><span class="badge bg-primary-glow" style="background:rgba(108,99,255,0.15);color:#6C63FF;">${r[4]}</span></td>
                    </tr>`
            ).join('');
            document.getElementById('statSamples').textContent = data.stats.samples;
            document.getElementById('statFeatures').textContent = data.stats.features;
            document.getElementById('statClasses').textContent = data.stats.classes;
        }
    } catch (e) {
        console.error('Dataset load error:', e);
    }
}

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  TRAIN MODELS
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
async function trainModels() {
    const btn = document.getElementById('btnTrain');
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner-glow me-2"></span> Training...';

    document.getElementById('trainStatus').textContent = '⏳ Training in progress...';

    try {
        const res = await fetch('/api/train', { method: 'POST' });
        const data = await res.json();

        if (data.status === 'ok') {
            trained = true;
            metricsData = data.metrics;
            bestModel = data.best_model;

            renderMetrics(metricsData);

            document.getElementById('bestModelDisplay').innerHTML =
                `<span class="text-primary-glow fw-600">${bestModel}</span> &middot; Accuracy ${(metricsData.find(m => m.model === bestModel)?.accuracy * 100 || 0).toFixed(1)}%`;

            document.getElementById('trainStatus').textContent = '✅ Trained successfully';
            document.getElementById('statusBadge').innerHTML =
                `<i class="bi bi-circle-fill me-1" style="font-size:10px;color:#00E676;"></i> Model Ready`;

            await generateViz();
            document.getElementById('predModelName').textContent = bestModel;

        } else {
            document.getElementById('trainStatus').textContent = '❌ Training failed';
            console.error(data.error);
        }
    } catch (e) {
        console.error('Train error:', e);
        document.getElementById('trainStatus').textContent = '❌ Error';
    }

    btn.disabled = false;
    btn.innerHTML = '<i class="bi bi-play-fill me-1"></i> Train All';
}

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  RENDER METRICS
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function renderMetrics(metrics) {
    const tbody = document.getElementById('metricsBody');
    tbody.innerHTML = metrics.map(m => {
        const acc = (m.accuracy * 100);
        let badge = 'medium';
        if (acc >= 90) badge = 'high';
        else if (acc < 70) badge = 'low';
        return `<tr>
                    <td><strong>${m.model}</strong></td>
                    <td><span class="accuracy-badge ${badge}">${acc.toFixed(1)}%</span></td>
                    <td>${(m.precision || 0).toFixed(3)}</td>
                    <td>${(m.recall || 0).toFixed(3)}</td>
                    <td>${(m.f1 || 0).toFixed(3)}</td>
                    <td><i class="bi bi-check-circle-fill" style="color:#00E676;"></i> done</td>
                </tr>`;
    }).join('');
}

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  GENERATE VISUALISATIONS
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
async function generateViz() {
    if (!trained) return;
    try {
        const cmRes = await fetch('/api/viz/confusion');
        const cmData = await cmRes.json();
        if (cmData.status === 'ok') {
            document.getElementById('confusionViz').innerHTML =
                `<img src="${cmData.image}" alt="Confusion Matrix" />`;
        }

        const rocRes = await fetch('/api/viz/roc');
        const rocData = await rocRes.json();
        if (rocData.status === 'ok') {
            document.getElementById('rocViz').innerHTML =
                `<img src="${rocData.image}" alt="ROC Curves" />`;
        }
    } catch (e) {
        console.error('Viz error:', e);
    }
}

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  PREDICT
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
async function predict() {
    const sl = parseFloat(document.getElementById('inputSL').value);
    const sw = parseFloat(document.getElementById('inputSW').value);
    const pl = parseFloat(document.getElementById('inputPL').value);
    const pw = parseFloat(document.getElementById('inputPW').value);

    if (isNaN(sl) || isNaN(sw) || isNaN(pl) || isNaN(pw)) {
        document.getElementById('predictionResult').innerHTML =
            `<div class="pred-class" style="color:#FF5252;">⚠️</div>
                     <div class="pred-prob">Please enter valid numbers</div>`;
        return;
    }

    try {
        const res = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ features: [sl, sw, pl, pw] })
        });
        const data = await res.json();

        if (data.status === 'ok') {
            const cls = data.prediction;
            const prob = (data.probability * 100).toFixed(1);
            document.getElementById('predictionResult').innerHTML = `
                        <div class="pred-class">${cls}</div>
                        <div class="pred-prob">Confidence: ${prob}%</div>
                    `;
            document.getElementById('predConfidence').textContent = `${prob}%`;
            document.getElementById('predModelName').textContent = data.model || bestModel || 'Random Forest';
        } else {
            document.getElementById('predictionResult').innerHTML =
                `<div class="pred-class" style="color:#FF5252;">Error</div>
                         <div class="pred-prob">${data.error || 'Prediction failed'}</div>`;
        }
    } catch (e) {
        console.error('Prediction error:', e);
        document.getElementById('predictionResult').innerHTML =
            `<div class="pred-class" style="color:#FF5252;">⚠️</div>
                     <div class="pred-prob">Network error</div>`;
    }
}

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  INIT
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
loadDataset();

// Auto-train after a short delay
setTimeout(() => {
    trainModels();
}, 600);

// Enter key on prediction inputs
document.querySelectorAll('#panel-predict .form-control-glow').forEach(inp => {
    inp.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') predict();
    });
});

console.log('🚀 Predictive Modeling Web App ready');