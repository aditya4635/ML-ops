const API_BASE = `${window.location.protocol}//${window.location.hostname}:8000`;
const POLL_INTERVAL = 5000;

let gaugeCharts = {};
let fraudDistChart = null;

const themeBtn = document.getElementById('themeToggle');
const themeIcon = themeBtn.querySelector('.icon');

const moonSvg = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12.79A9 9 0 1111.21 3 7 7 0 0021 12.79z"/></svg>`;
const sunSvg = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="5"/><path d="M12 1v2M12 21v2M4.22 4.22l1.42 1.42M18.36 18.36l1.42 1.42M1 12h2M21 12h2M4.22 19.78l1.42-1.42M18.36 5.64l1.42-1.42"/></svg>`;

function applyTheme(isDark) {
    if (isDark) {
        document.body.classList.add('dark-theme');
        themeIcon.innerHTML = sunSvg;
    } else {
        document.body.classList.remove('dark-theme');
        themeIcon.innerHTML = moonSvg;
    }
    themeIcon.style.opacity = '1';

    const trackColor = isDark ? 'rgba(255,255,255,0.04)' : '#ebebeb';
    if (typeof gaugeCharts !== 'undefined') {
        Object.values(gaugeCharts).forEach(chart => {
            if(chart && chart.data && chart.data.datasets.length > 0) {
                chart.data.datasets[0].backgroundColor[1] = trackColor;
                chart.update();
            }
        });
    }
}

if (localStorage.getItem('theme') === 'dark') {
    applyTheme(true);
}

themeBtn.addEventListener('click', () => {
    themeIcon.style.opacity = '0';
    themeIcon.style.transform = 'rotate(180deg)';
    setTimeout(() => {
        const willBeDark = !document.body.classList.contains('dark-theme');
        localStorage.setItem('theme', willBeDark ? 'dark' : 'light');
        applyTheme(willBeDark);
        themeIcon.style.transform = 'rotate(0deg)';
    }, 400);
});

        function createGauge(canvasId, value, color) {
            const ctx = document.getElementById(canvasId);
            if (!ctx) return null;

            if (gaugeCharts[canvasId]) {
                gaugeCharts[canvasId].destroy();
            }

            const v = value || 0;
            const isDark = document.body.classList.contains('dark-theme');
            const bgTrack = isDark ? 'rgba(255,255,255,0.04)' : '#ebebeb';
            gaugeCharts[canvasId] = new Chart(ctx, {
                type: 'doughnut',
                data: {
                    datasets: [{
                        data: [v, 1 - v],
                        backgroundColor: [color, bgTrack],
                        borderWidth: 0,
                        cutout: '78%',
                    }]
                },
                options: {
                    responsive: false,
                    plugins: { legend: { display: false }, tooltip: { enabled: false } },
                    rotation: -90,
                    circumference: 180,
                    animation: { duration: 800, easing: 'easeOutQuart' },
                }
            });

            return gaugeCharts[canvasId];
        }

        function updateDashboard(data) {
            if (!data) return;

            const stats = data.stats || {};
            const live = data.live_metrics || {};
            const model = data.model_metrics || {};
            const shap = data.shap_importance || {};
            const txs = data.recent_transactions || [];
            const alerts = data.alerts || [];

            const txCount = stats.transactions_count || 0;
            document.getElementById('totalTx').textContent = txCount.toLocaleString();
            document.getElementById('totalTxSub').textContent = 'In database';

            const predCount = stats.predictions_count || 0;
            document.getElementById('totalPred').textContent = predCount.toLocaleString();
            document.getElementById('totalPredSub').textContent = 'Total processed';

            const fbCount = stats.feedback_count || 0;
            document.getElementById('totalFeedback').textContent = fbCount.toLocaleString();
            document.getElementById('totalFeedbackSub').textContent = 'Ground-truth labels';

            const alertCount = stats.alerts_count || 0;
            document.getElementById('totalAlerts').textContent = alertCount;
            document.getElementById('totalAlertsSub').textContent = alertCount > 0 ? 'Attention needed' : 'All clear';

            const f1 = live.f1_score ?? model.f1_score ?? null;
            const prec = live.precision ?? model.precision ?? null;
            const rec = live.recall ?? model.recall ?? null;

            if (f1 !== null) {
                createGauge('gaugeF1', f1, '#6b7280');
                document.getElementById('f1Value').textContent = f1.toFixed(2);
            }
            if (prec !== null) {
                createGauge('gaugePrecision', prec, '#222222');
                document.getElementById('precisionValue').textContent = prec.toFixed(2);
            }
            if (rec !== null) {
                createGauge('gaugeRecall', rec, '#717171');
                document.getElementById('recallValue').textContent = rec.toFixed(2);
            }

            const shapContainer = document.getElementById('shapContainer');
            if (Object.keys(shap).length > 0) {
                const entries = Object.entries(shap).slice(0, 8);
                const maxVal = Math.max(...entries.map(([, v]) => Math.abs(v)), 0.01);
                let html = '';
                entries.forEach(([feat, val]) => {
                    const pct = Math.min((Math.abs(val) / maxVal) * 100, 100);
                    const cls = val >= 0 ? 'positive' : 'negative';
                    const name = feat.replace(/_/g, ' ');
                    html += `
                        <div class="shap-bar">
                            <span class="shap-feature" title="${feat}">${name}</span>
                            <div class="shap-bar-track">
                                <div class="shap-bar-fill ${cls}" style="width:${pct}%"></div>
                            </div>
                            <span class="shap-val">${val.toFixed(3)}</span>
                        </div>`;
                });
                shapContainer.innerHTML = html;
            }

            const cmContainer = document.getElementById('cmContainer');
            const cm = live.confusion_matrix || (model ? model.confusion_matrix : null);
            if (cm && cm.length === 2) {
                cmContainer.innerHTML = `
                    <div class="cm-grid">
                        <div class="cm-label"></div>
                        <div class="cm-label">Pred: Legit</div>
                        <div class="cm-label">Pred: Fraud</div>
                        <div class="cm-label">Actual:<br>Legit</div>
                        <div class="cm-cell cm-tn">${cm[0][0]}<span class="cm-cell-label">TN</span></div>
                        <div class="cm-cell cm-fp">${cm[0][1]}<span class="cm-cell-label">FP</span></div>
                        <div class="cm-label">Actual:<br>Fraud</div>
                        <div class="cm-cell cm-fn">${cm[1][0]}<span class="cm-cell-label">FN</span></div>
                        <div class="cm-cell cm-tp">${cm[1][1]}<span class="cm-cell-label">TP</span></div>
                    </div>`;
            }

            if (txs.length > 0) {
                const riskCounts = { CRITICAL: 0, HIGH: 0, MEDIUM: 0, LOW: 0, MINIMAL: 0 };
                txs.forEach(tx => { riskCounts[tx.risk_level] = (riskCounts[tx.risk_level] || 0) + 1; });

                const ctx = document.getElementById('fraudDistChart');
                if (fraudDistChart) fraudDistChart.destroy();
                fraudDistChart = new Chart(ctx, {
                    type: 'bar',
                    data: {
                        labels: Object.keys(riskCounts),
                        datasets: [{
                            data: Object.values(riskCounts),
                            backgroundColor: ['#FF385C', '#ffb400', '#b0b0b0', '#222222', '#008a05'],
                            borderRadius: 6,
                            borderSkipped: false,
                        }]
                    },
                    options: {
                        responsive: true, maintainAspectRatio: false,
                        plugins: { legend: { display: false } },
                        scales: {
                            x: { grid: { display: false }, ticks: { color: '#64748b', font: { size: 10 } } },
                            y: { grid: { color: 'rgba(255,255,255,0.04)' }, ticks: { color: '#64748b', stepSize: 1 } }
                        }
                    }
                });
            }

            const txFeed = document.getElementById('txFeed');
            if (txs.length > 0) {
                let txHtml = '';
                txs.forEach(tx => {
                    const amtColor = tx.is_fraud_predicted ? 'var(--accent-rose)' : 'var(--text-primary)';
                    txHtml += `
                        <div class="tx-item">
                            <div class="tx-risk-indicator ${tx.risk_level}"></div>
                            <div class="tx-details">
                                <div class="tx-id">${tx.transaction_id}</div>
                                <div class="tx-category">${tx.merchant_category}</div>
                            </div>
                            <div class="tx-meta">
                                <div class="tx-amount" style="color:${amtColor}">$${tx.amount.toFixed(2)}</div>
                                <div class="tx-prob">${(tx.fraud_probability * 100).toFixed(1)}% risk</div>
                            </div>
                        </div>`;
                });
                txFeed.innerHTML = txHtml;
            }

            const alertsContainer = document.getElementById('alertsContainer');
            if (alerts.length > 0) {
                let alertHtml = '';
                alerts.forEach(a => {
                    alertHtml += `
                        <div class="alert-item">
                            ${a.message}
                            <div class="alert-time">${a.created_at || ''}</div>
                        </div>`;
                });
                alertsContainer.innerHTML = alertHtml;
            }

            const badge = document.getElementById('statusBadge');
            const statusText = document.getElementById('statusText');
            const dot = badge.querySelector('.status-dot');
            badge.className = 'status-badge healthy';
            dot.className = 'status-dot healthy';
            statusText.textContent = 'System Healthy';

            document.getElementById('lastUpdated').textContent =
                'Updated: ' + new Date().toLocaleTimeString();
        }

        async function fetchDashboardData() {
            try {
                const res = await fetch(`${API_BASE}/dashboard-data`);
                if (!res.ok) throw new Error(`HTTP ${res.status}`);
                const data = await res.json();
                updateDashboard(data);
            } catch (err) {
                console.error('Dashboard fetch error:', err);
                const badge = document.getElementById('statusBadge');
                const statusText = document.getElementById('statusText');
                const dot = badge.querySelector('.status-dot');
                badge.className = 'status-badge degraded';
                dot.className = 'status-dot degraded';
                statusText.textContent = 'Connection Error';
            }
        }

        console.log("Initializing dashboard, connecting to:", API_BASE);
        fetchDashboardData();
        setInterval(fetchDashboardData, POLL_INTERVAL);