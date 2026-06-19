/**
 * P4 RAG Hybride Contextualisé — Frontend v5
 *
 * Features:
 * - Streaming responses (real-time token display)
 * - Dark / Light theme toggle
 * - Multi-language (FR / EN / AR)
 * - Answer Quality Score (Faithfulness heuristic)
 * - Chunk Highlighter (matches question keywords in sources)
 * - Feedback system (thumbs up/down)
 * - Interactive citations with chunk highlighting
 * - Hybrid Fusion Inspector (BM25 + Dense scores)
 *
 * @author HAJJI Mohamed (T22002)
 */

// ============================================================================
// i18n Translations
// ============================================================================

const TRANSLATIONS = {
    fr: {
        app_title: 'P4 RAG Hybride',
        app_subtitle: 'Retrieval-Augmented Generation — HAJJI Mohamed',
        loading: 'Chargement…',
        llm_model: 'Modèle LLM',
        loading_models: 'Chargement des modèles…',
        files: 'Fichiers',
        chunks: 'Chunks',
        tokens: 'Tokens',
        variants: 'Variantes',
        active_model: 'Modèle actif',
        ask_question: 'Posez votre question',
        ask_btn: 'Poser',
        filter_docs: 'Filtrer par document (RAG ciblé) :',
        select_all: 'Tout cocher',
        deselect_all: 'Tout décocher',
        no_docs_indexed: 'Aucun document indexé. Ajoutez des documents ci-dessous.',
        variant_label: 'Variante :',
        sources_found: 'Sources retrouvées',
        latency_comparison: 'Comparaison des latences',
        empty_start: 'Posez une question pour commencer',
        empty_hint: '5 variantes : BM25, Dense, Hybrid RRF, Reranker, Query Rewriting',
        corpus_management: 'Gestion du Corpus de Documents',
        add_document: 'Ajouter un Document',
        file_label: 'Fichier (PDF, TXT, DOCX) :',
        drop_zone: 'Glissez-déposez ou cliquez ici',
        no_file: 'Aucun fichier sélectionné',
        category: 'Catégorie :',
        cat_general: 'Général (Racine)',
        cat_cours: 'Cours (Cours/)',
        cat_td: 'TD (Tds/)',
        cat_examen: 'Examen (Examens/)',
        import_file: 'Importer le fichier',
        current_docs: 'Documents Actuels',
        refresh: 'Actualiser',
        th_name: 'Nom',
        th_category: 'Catégorie',
        th_size: 'Taille',
        th_actions: 'Actions',
        loading_files: 'Chargement des fichiers...',
        rebuild_index: 'Reconstruire l\'Index de Recherche',
        rebuild_desc: 'Après avoir ajouté ou supprimé des documents, reconstruisez l\'index.',
        rebuild_btn: 'Reconstruire l\'Index',
        indexing: 'Indexation en cours...',
        generating: 'Génération en cours…',
        export_label: 'Exporter :',
        download: 'Télécharger',
        ollama_offline: 'Ollama non connecté',
        ollama_instruction: 'Lancez Ollama puis rechargez :',
        retry: 'Réessayer',
        feedback_label: 'Cette réponse était utile ?',
        quality_excellent: 'Excellente pertinence',
        quality_good: 'Bonne pertinence',
        quality_low: 'Pertinence faible',
    },
    en: {
        app_title: 'P4 RAG Hybrid',
        app_subtitle: 'Retrieval-Augmented Generation — HAJJI Mohamed',
        loading: 'Loading…',
        llm_model: 'LLM Model',
        loading_models: 'Loading models…',
        files: 'Files',
        chunks: 'Chunks',
        tokens: 'Tokens',
        variants: 'Variants',
        active_model: 'Active model',
        ask_question: 'Ask your question',
        ask_btn: 'Ask',
        filter_docs: 'Filter by document (targeted RAG):',
        select_all: 'Select all',
        deselect_all: 'Deselect all',
        no_docs_indexed: 'No documents indexed. Add documents below.',
        variant_label: 'Variant:',
        sources_found: 'Sources found',
        latency_comparison: 'Latency comparison',
        empty_start: 'Ask a question to start',
        empty_hint: '5 variants: BM25, Dense, Hybrid RRF, Reranker, Query Rewriting',
        corpus_management: 'Document Corpus Management',
        add_document: 'Add a Document',
        file_label: 'File (PDF, TXT, DOCX):',
        drop_zone: 'Drag & drop or click here',
        no_file: 'No file selected',
        category: 'Category:',
        cat_general: 'General (Root)',
        cat_cours: 'Course (Cours/)',
        cat_td: 'Lab (Tds/)',
        cat_examen: 'Exam (Examens/)',
        import_file: 'Import file',
        current_docs: 'Current Documents',
        refresh: 'Refresh',
        th_name: 'Name',
        th_category: 'Category',
        th_size: 'Size',
        th_actions: 'Actions',
        loading_files: 'Loading files...',
        rebuild_index: 'Rebuild Search Index',
        rebuild_desc: 'After adding or removing documents, rebuild the index to update ChromaDB and BM25.',
        rebuild_btn: 'Rebuild Index',
        indexing: 'Indexing in progress...',
        generating: 'Generating…',
        export_label: 'Export:',
        download: 'Download',
        ollama_offline: 'Ollama not connected',
        ollama_instruction: 'Start Ollama then reload:',
        retry: 'Retry',
        feedback_label: 'Was this answer helpful?',
        quality_excellent: 'Excellent relevance',
        quality_good: 'Good relevance',
        quality_low: 'Low relevance',
    },
    ar: {
        app_title: 'P4 RAG هجين',
        app_subtitle: 'توليد معزز بالاسترجاع — HAJJI Mohamed',
        loading: 'جارٍ التحميل…',
        llm_model: 'نموذج الذكاء الاصطناعي',
        loading_models: 'جارٍ تحميل النماذج…',
        files: 'ملفات',
        chunks: 'مقاطع',
        tokens: 'توكن',
        variants: 'نسخ',
        active_model: 'النموذج النشط',
        ask_question: 'اطرح سؤالك',
        ask_btn: 'إرسال',
        filter_docs: 'تصفية حسب المستند:',
        select_all: 'تحديد الكل',
        deselect_all: 'إلغاء تحديد الكل',
        no_docs_indexed: 'لا توجد مستندات مفهرسة. أضف مستندات أدناه.',
        variant_label: 'النسخة:',
        sources_found: 'المصادر المعثور عليها',
        latency_comparison: 'مقارنة زمن الاستجابة',
        empty_start: 'اطرح سؤالاً للبدء',
        empty_hint: '5 نسخ: BM25، Dense، Hybrid RRF، Reranker، Query Rewriting',
        corpus_management: 'إدارة مجموعة المستندات',
        add_document: 'إضافة مستند',
        file_label: 'ملف (PDF, TXT, DOCX):',
        drop_zone: 'اسحب وأفلت أو انقر هنا',
        no_file: 'لم يتم اختيار ملف',
        category: 'الفئة:',
        cat_general: 'عام (الجذر)',
        cat_cours: 'دروس (Cours/)',
        cat_td: 'تمارين (Tds/)',
        cat_examen: 'امتحانات (Examens/)',
        import_file: 'استيراد الملف',
        current_docs: 'المستندات الحالية',
        refresh: 'تحديث',
        th_name: 'الاسم',
        th_category: 'الفئة',
        th_size: 'الحجم',
        th_actions: 'إجراءات',
        loading_files: 'جارٍ تحميل الملفات...',
        rebuild_index: 'إعادة بناء فهرس البحث',
        rebuild_desc: 'بعد إضافة أو حذف مستندات، أعد بناء الفهرس.',
        rebuild_btn: 'إعادة بناء الفهرس',
        indexing: 'جارٍ الفهرسة...',
        generating: 'جارٍ التوليد…',
        export_label: 'تصدير:',
        download: 'تحميل',
        ollama_offline: 'Ollama غير متصل',
        ollama_instruction: 'شغّل Ollama ثم أعد التحميل:',
        retry: 'إعادة المحاولة',
        feedback_label: 'هل كانت هذه الإجابة مفيدة؟',
        quality_excellent: 'صلة ممتازة',
        quality_good: 'صلة جيدة',
        quality_low: 'صلة منخفضة',
    }
};

let currentLang = localStorage.getItem('rag_lang') || 'fr';
let currentTheme = localStorage.getItem('rag_theme') || 'dark';

function t(key) {
    return (TRANSLATIONS[currentLang] && TRANSLATIONS[currentLang][key]) ||
           (TRANSLATIONS['fr'][key]) || key;
}

function applyTranslations() {
    document.querySelectorAll('[data-i18n]').forEach(el => {
        const key = el.getAttribute('data-i18n');
        el.textContent = t(key);
    });
    document.querySelector('#question-input')?.setAttribute(
        'placeholder',
        currentLang === 'ar'
            ? 'مثال: ما هو RAG ؟'
            : currentLang === 'en'
            ? 'Ex: What is RAG? How does attention work in Transformers?'
            : 'Ex: Qu\'est-ce que le RAG ? Comment fonctionne l\'attention dans les Transformers ?'
    );
}

function setLang(lang) {
    currentLang = lang;
    localStorage.setItem('rag_lang', lang);
    document.documentElement.setAttribute('data-lang', lang);
    document.querySelectorAll('.lang-btn').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.lang === lang);
    });
    applyTranslations();
}

function toggleTheme() {
    currentTheme = currentTheme === 'dark' ? 'light' : 'dark';
    localStorage.setItem('rag_theme', currentTheme);
    document.documentElement.setAttribute('data-theme', currentTheme);
}

// Apply on load
document.documentElement.setAttribute('data-theme', currentTheme);
document.documentElement.setAttribute('data-lang', currentLang);


(function () {
    'use strict';

    // ========================================================================
    // State
    // ========================================================================

    const state = {
        selectedVariant: 'v3',
        compareMode: false,
        compareVariants: new Set(['v1','v2','v3']),
        variants: [],
        isLoading: false,
        activeModel: '',
        modelDropdownOpen: false,
        corpusOpen: false,
        isReindexing: false,
        allFiles: [],
        selectedFiles: [],
        // Last results for export
        _lastQuestion: '',
        _lastResults: [],
        _lastMode: 'single',
        // Streaming
        _streamingController: null,
        // Feedback
        _lastFeedback: null,
    };

    // ========================================================================
    // DOM References
    // ========================================================================

    const dom = {
        // Header
        ollamaDot: document.getElementById('ollama-dot'),
        ollamaLabel: document.getElementById('ollama-label'),
        indexDot: document.getElementById('index-dot'),
        indexLabel: document.getElementById('index-label'),

        // Model selector
        modelSelectorWrap: document.getElementById('model-selector-wrap'),
        modelSelectorTrigger: document.getElementById('model-selector-trigger'),
        modelActiveName: document.getElementById('model-active-name'),
        modelDropdown: document.getElementById('model-dropdown'),
        modelList: document.getElementById('model-list'),

        // Stats
        statFiles: document.getElementById('stat-files'),
        statChunks: document.getElementById('stat-chunks'),
        statTokens: document.getElementById('stat-tokens'),
        statVariants: document.getElementById('stat-variants'),
        statModelName: document.getElementById('stat-model-name'),

        // Question
        questionInput: document.getElementById('question-input'),
        btnAsk: document.getElementById('btn-ask'),
        variantSelector: document.getElementById('variant-selector'),

        // Results
        resultsSection: document.getElementById('results-section'),
        answerCard: document.getElementById('answer-card'),
        answerVariant: document.getElementById('answer-variant'),
        answerModelTag: document.getElementById('answer-model-tag'),
        answerTime: document.getElementById('answer-time'),
        answerText: document.getElementById('answer-text'),
        metricsPanel: document.getElementById('metrics-panel'),
        sourcesCount: document.getElementById('sources-count'),
        chunksGrid: document.getElementById('chunks-grid'),

        // Compare
        compareResults: document.getElementById('compare-results'),
        compareGrid: document.getElementById('compare-grid'),
        chartBars: document.getElementById('chart-bars'),

        // Corpus Management
        corpusToggle: document.getElementById('corpus-toggle'),
        corpusBody: document.getElementById('corpus-body'),
        corpusToggleArrow: document.querySelector('.corpus-toggle-arrow'),
        uploadForm: document.getElementById('upload-form'),
        uploadFile: document.getElementById('upload-file'),
        uploadType: document.getElementById('upload-type'),
        btnUpload: document.getElementById('btn-upload'),
        dropZone: document.getElementById('drop-zone'),
        selectedFileName: document.getElementById('selected-file-name'),
        filesListTbody: document.getElementById('files-list-tbody'),
        btnRefreshFiles: document.getElementById('btn-refresh-files'),
        btnReindex: document.getElementById('btn-reindex'),
        reindexStatusContainer: document.getElementById('reindex-status-container'),
        reindexStatusText: document.getElementById('reindex-status-text'),

        // States
        emptyState: document.getElementById('empty-state'),
        loadingOverlay: document.getElementById('loading-overlay'),
        loadingText: document.getElementById('loading-text'),
        loadingSubtext: document.getElementById('loading-subtext'),
        errorBanner: document.getElementById('error-banner'),
        errorMessage: document.getElementById('error-message'),
        ollamaWarning: document.getElementById('ollama-warning'),

        // Document filter
        documentFilterSection: document.getElementById('document-filter-section'),
        filterChipsContainer: document.getElementById('filter-chips-container'),
        btnSelectAllFiles: document.getElementById('btn-select-all-files'),
        btnDeselectAllFiles: document.getElementById('btn-deselect-all-files'),

        // New v5 elements
        qualityScoreBadge: document.getElementById('quality-score-badge'),
        qualityScoreText: document.getElementById('quality-score-text'),
        answerFeedback: document.getElementById('answer-feedback'),
        feedbackUp: document.getElementById('feedback-up'),
        feedbackDown: document.getElementById('feedback-down'),
    };

    // ========================================================================
    // Variant Metadata
    // ========================================================================

    const variantColors = {
        v1: '#10b981',
        v2: '#06b6d4',
        v3: '#6366f1',
        v4: '#f59e0b',
        v5: '#ef4444',
    };

    const variantNames = {
        v1: 'V1 — BM25',
        v2: 'V2 — Dense',
        v3: 'V3 — Hybrid RRF',
        v4: 'V4 — Reranker',
        v5: 'V5 — Query Rewriting',
    };

    // Model performance hints
    const modelHints = {
        'llama3.2:latest': { badge: '⚡ Ultra-rapide', speed: 5, quality: 3, color: '#10b981' },
        'llama3.2:3b': { badge: '⚡ Ultra-rapide', speed: 5, quality: 3, color: '#10b981' },
        'mistral:7b-instruct': { badge: '🎯 Recommandé', speed: 3, quality: 5, color: '#6366f1' },
        'mistral:latest': { badge: '⚖️ Équilibré', speed: 3, quality: 4, color: '#f59e0b' },
    };

    // ========================================================================
    // API Calls
    // ========================================================================

    async function apiGet(endpoint) {
        const response = await fetch(endpoint);
        if (!response.ok) {
            const err = await response.json().catch(() => ({ detail: response.statusText }));
            throw new Error(err.detail || response.statusText);
        }
        return response.json();
    }

    async function apiPost(endpoint, body) {
        const response = await fetch(endpoint, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });
        if (!response.ok) {
            const err = await response.json().catch(() => ({ detail: response.statusText }));
            throw new Error(err.detail || response.statusText);
        }
        return response.json();
    }

    // ========================================================================
    // Initialization
    // ========================================================================

    async function init() {
        setupEventListeners();
        autoResizeTextarea();
        // Apply language & translations
        applyTranslations();

        // Load in parallel
        await Promise.allSettled([
            checkHealth(),
            loadModels(),
            loadVariants(),
            loadCorpusStats(),
            checkReindexStatus(),
            loadFilterFiles(),
        ]);
    }

    function setupEventListeners() {
        dom.btnAsk.addEventListener('click', handleAsk);

        dom.questionInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                handleAsk();
            }
        });

        dom.questionInput.addEventListener('input', autoResizeTextarea);

        // Model dropdown toggle
        dom.modelSelectorTrigger.addEventListener('click', (e) => {
            e.stopPropagation();
            toggleModelDropdown();
        });

        // Close dropdown on outside click
        document.addEventListener('click', () => {
            if (state.modelDropdownOpen) closeModelDropdown();
        });

        dom.modelDropdown.addEventListener('click', (e) => e.stopPropagation());

        // Document filter events
        dom.btnSelectAllFiles.addEventListener('click', () => {
            state.selectedFiles = [...state.allFiles];
            dom.filterChipsContainer.querySelectorAll('.filter-chip').forEach(chip => {
                chip.classList.add('active');
            });
        });

        dom.btnDeselectAllFiles.addEventListener('click', () => {
            state.selectedFiles = [];
            dom.filterChipsContainer.querySelectorAll('.filter-chip').forEach(chip => {
                chip.classList.remove('active');
            });
        });

        setupCorpusEventListeners();
    }

    function autoResizeTextarea() {
        const el = dom.questionInput;
        el.style.height = 'auto';
        el.style.height = Math.min(el.scrollHeight, 120) + 'px';
    }

    // ========================================================================
    // Health Check
    // ========================================================================

    async function checkHealth() {
        try {
            const data = await apiGet('/api/health');

            // Ollama
            if (data.ollama && data.ollama.running) {
                dom.ollamaDot.className = 'status-dot online';
                dom.ollamaLabel.textContent = `Ollama ✓`;
                if (dom.ollamaWarning) dom.ollamaWarning.style.display = 'none';
            } else {
                dom.ollamaDot.className = 'status-dot offline';
                dom.ollamaLabel.textContent = 'Ollama ✗';
                if (dom.ollamaWarning) dom.ollamaWarning.style.display = 'flex';
            }

            // Index
            if (data.index && data.index.exists) {
                dom.indexDot.className = 'status-dot online';
                dom.indexLabel.textContent = 'Index ✓';
            } else {
                dom.indexDot.className = 'status-dot offline';
                dom.indexLabel.textContent = 'Index ✗';
            }

            // Active model from health
            if (data.ollama && data.ollama.configured_model) {
                state.activeModel = data.ollama.configured_model;
                updateModelDisplay(state.activeModel);
            }

            // Groq Status Badge
            const groqDot = document.getElementById('groq-dot');
            const groqLabel = document.getElementById('groq-label');
            const groqBadge = document.getElementById('groq-status');
            
            const isGroqActive = state.activeModel.startsWith('groq/');
            if (isGroqActive) {
                if (groqBadge) groqBadge.style.display = 'flex';
                if (data.groq && data.groq.configured) {
                    if (groqDot) groqDot.className = 'status-dot online';
                    if (groqLabel) groqLabel.textContent = 'Groq API ✓';
                } else {
                    if (groqDot) groqDot.className = 'status-dot offline';
                    if (groqLabel) groqLabel.textContent = 'Groq API ✗ (Clé manquante)';
                }
            } else {
                if (groqBadge) groqBadge.style.display = 'none';
            }
        } catch (e) {
            dom.ollamaDot.className = 'status-dot offline';
            dom.indexDot.className = 'status-dot offline';
            if (dom.ollamaWarning) dom.ollamaWarning.style.display = 'flex';
        }
    }

    // ========================================================================
    // Model Selector
    // ========================================================================

    async function loadModels() {
        try {
            const data = await apiGet('/api/models');
            state.activeModel = data.active || '';
            updateModelDisplay(state.activeModel);
            renderModelList(data.models || []);
        } catch (e) {
            dom.modelActiveName.textContent = 'Non disponible';
            dom.modelList.innerHTML = '<div class="model-loading" style="color:var(--accent-red)">Ollama non connecté</div>';
        }
    }

    function updateModelDisplay(modelName) {
        // Short display name
        const short = modelName.split(':')[0];
        dom.modelActiveName.textContent = modelName || 'Aucun modèle';
        if (dom.statModelName) dom.statModelName.textContent = short || '—';
    }

    function renderModelList(models) {
        if (!models.length) {
            dom.modelList.innerHTML = '<div class="model-loading">Aucun modèle LLM trouvé</div>';
            return;
        }

        dom.modelList.innerHTML = models.map((m) => {
            const hint = modelHints[m.name] || {};
            const isActive = m.name === state.activeModel;
            const stars = hint.quality ? '★'.repeat(hint.quality) + '☆'.repeat(5 - hint.quality) : '';
            return `
            <div class="model-item ${isActive ? 'active' : ''}" data-model="${escapeHtml(m.name)}" id="model-item-${m.name.replace(/[^a-z0-9]/gi, '_')}">
                <div class="model-item-left">
                    <div class="model-item-name">${escapeHtml(m.name)}</div>
                    <div class="model-item-meta">${m.params} · ${m.size_gb}GB · ${m.quant}</div>
                    ${stars ? `<div class="model-stars" title="Qualité">${stars}</div>` : ''}
                </div>
                <div class="model-item-right">
                    ${hint.badge ? `<span class="model-badge" style="color:${hint.color || '#94a3b8'}">${hint.badge}</span>` : ''}
                    ${isActive ? '<span class="model-check">✓</span>' : ''}
                </div>
            </div>
            `;
        }).join('');

        // Click handlers
        dom.modelList.querySelectorAll('.model-item').forEach((el) => {
            el.addEventListener('click', () => selectModel(el.dataset.model));
        });
    }

    async function selectModel(modelName) {
        if (modelName === state.activeModel) {
            closeModelDropdown();
            return;
        }

        // Optimistic UI update
        const prevModel = state.activeModel;
        state.activeModel = modelName;
        updateModelDisplay(modelName);

        // Update item active states
        dom.modelList.querySelectorAll('.model-item').forEach((el) => {
            const isActive = el.dataset.model === modelName;
            el.classList.toggle('active', isActive);
            const check = el.querySelector('.model-check');
            if (isActive && !check) {
                el.querySelector('.model-item-right').insertAdjacentHTML('beforeend', '<span class="model-check">✓</span>');
            } else if (!isActive && check) {
                check.remove();
            }
        });

        closeModelDropdown();

        try {
            await apiPost('/api/set-model', { model: modelName });
            showToast(`✅ Modèle changé : ${modelName}`, 'success');
            await checkHealth();
        } catch (e) {
            // Rollback
            state.activeModel = prevModel;
            updateModelDisplay(prevModel);
            showToast(`❌ Erreur changement modèle`, 'error');
        }
    }

    function toggleModelDropdown() {
        state.modelDropdownOpen = !state.modelDropdownOpen;
        dom.modelDropdown.classList.toggle('open', state.modelDropdownOpen);
        dom.modelSelectorTrigger.classList.toggle('open', state.modelDropdownOpen);
    }

    function closeModelDropdown() {
        state.modelDropdownOpen = false;
        dom.modelDropdown.classList.remove('open');
        dom.modelSelectorTrigger.classList.remove('open');
    }

    // ========================================================================
    // Load Variants
    // ========================================================================

    async function loadVariants() {
        try {
            const data = await apiGet('/api/variants');
            state.variants = data.variants || [];
            renderVariantSelector();
        } catch (e) {
            console.error('Failed to load variants:', e);
        }
    }

    function renderVariantSelector() {
        // Keep the label
        const label = dom.variantSelector.querySelector('.variant-selector-label');
        dom.variantSelector.innerHTML = '';
        if (label) dom.variantSelector.appendChild(label);
        else {
            const newLabel = document.createElement('span');
            newLabel.className = 'variant-selector-label';
            newLabel.textContent = 'Variante :';
            dom.variantSelector.appendChild(newLabel);
        }

        // Variant buttons (no emoji)
        state.variants.forEach((v) => {
            const btn = document.createElement('button');
            btn.className = 'variant-btn' + (v.id === state.selectedVariant ? ' active' : '');
            btn.disabled = !v.available;
            btn.textContent = v.name;  // name already includes the label, no emoji
            btn.title = v.description;
            btn.dataset.variant = v.id;
            btn.style.setProperty('--variant-color', variantColors[v.id] || 'var(--accent-primary)');

            btn.addEventListener('click', () => {
                if (state.compareMode) return;
                state.selectedVariant = v.id;
                document.querySelectorAll('.variant-btn').forEach((b) => b.classList.remove('active'));
                btn.classList.add('active');
            });

            dom.variantSelector.appendChild(btn);
        });

        // Available count
        const availableCount = state.variants.filter((v) => v.available).length;
        dom.statVariants.textContent = availableCount;

        // ── Compare button + multi-select panel ──────────────────────────────
        const compareWrapper = document.createElement('div');
        compareWrapper.style.cssText = 'display:flex;flex-direction:column;gap:8px;margin-top:8px;';

        const compareBtn = document.createElement('button');
        compareBtn.className = 'compare-toggle';
        compareBtn.id = 'compare-toggle';
        compareBtn.innerHTML = '⚡ Comparer les variantes';

        // Panel shown when compare mode is ON
        const comparePanel = document.createElement('div');
        comparePanel.id = 'compare-panel';
        comparePanel.style.cssText = [
            'display:none;background:rgba(99,102,241,.08);border:1px solid rgba(99,102,241,.25);',
            'border-radius:10px;padding:12px 14px;gap:8px;flex-wrap:wrap;align-items:center;'
        ].join('');
        comparePanel.innerHTML = '<span style="color:#94a3b8;font-size:.78rem;font-weight:600;letter-spacing:.04em;">VARIANTES À COMPARER :</span>';

        // Checkboxes for each available variant
        state.variants.forEach((v) => {
            if (!v.available) return;
            const lbl = document.createElement('label');
            lbl.style.cssText = 'display:flex;align-items:center;gap:5px;cursor:pointer;font-size:.82rem;';
            const chk = document.createElement('input');
            chk.type = 'checkbox';
            chk.value = v.id;
            chk.checked = state.compareVariants.has(v.id);
            chk.style.accentColor = '#6366f1';
            chk.addEventListener('change', () => {
                if (chk.checked) state.compareVariants.add(v.id);
                else state.compareVariants.delete(v.id);
            });
            lbl.appendChild(chk);
            lbl.appendChild(document.createTextNode(v.name));  // no emoji
            comparePanel.appendChild(lbl);
        });

        compareBtn.addEventListener('click', () => {
            state.compareMode = !state.compareMode;
            compareBtn.classList.toggle('active', state.compareMode);
            compareBtn.textContent = state.compareMode ? 'Annuler comparaison' : 'Comparer les variantes';
            comparePanel.style.display = state.compareMode ? 'flex' : 'none';

            // Single-variant buttons: dim when compare mode active
            document.querySelectorAll('.variant-btn').forEach((b) => {
                b.style.opacity = state.compareMode ? '0.4' : '';
                b.style.pointerEvents = state.compareMode ? 'none' : '';
            });
        });

        compareWrapper.appendChild(compareBtn);
        compareWrapper.appendChild(comparePanel);
        dom.variantSelector.appendChild(compareWrapper);
    }

    // ========================================================================
    // Load Corpus Stats
    // ========================================================================

    async function loadCorpusStats() {
        try {
            const data = await apiGet('/api/corpus/stats');
            if (data.error) return;
            dom.statFiles.textContent = data.total_files || '—';
            dom.statChunks.textContent = data.total_chunks || '—';
            dom.statTokens.textContent = formatNumber(data.total_tokens || 0);
        } catch (e) {
            console.error('Failed to load corpus stats:', e);
        }
    }

    async function loadFilterFiles() {
        try {
            const data = await apiGet('/api/corpus/files');
            const files = data.files || [];
            state.allFiles = files.map(f => f.name);
            
            // Sync selectedFiles with allFiles
            state.selectedFiles = state.selectedFiles.filter(f => state.allFiles.includes(f));
            if (state.selectedFiles.length === 0 && files.length > 0) {
                state.selectedFiles = [...state.allFiles];
            }
            
            renderFilterChips();
        } catch (e) {
            console.error('Failed to load filter files:', e);
        }
    }

    function renderFilterChips() {
        if (state.allFiles.length === 0) {
            dom.filterChipsContainer.innerHTML = '<span class="filter-empty-text">Aucun document indexé dans le corpus. Utilisez le panneau ci-dessous pour ajouter et indexer vos documents.</span>';
            return;
        }
        
        dom.filterChipsContainer.innerHTML = state.allFiles.map(filename => {
            const isActive = state.selectedFiles.includes(filename);
            const ext = filename.split('.').pop().toLowerCase();
            const extLabels = { pdf: 'PDF', docx: 'DOCX', txt: 'TXT', md: 'MD' };
            const extLabel = extLabels[ext] || ext.toUpperCase();
            
            return `
                <div class="filter-chip ${isActive ? 'active' : ''}" data-file="${escapeHtml(filename)}">
                    <svg class="chip-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width:13px;height:13px;flex-shrink:0">
                        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/>
                    </svg>
                    <span class="chip-name" title="${escapeHtml(filename)}">${escapeHtml(filename)}</span>
                    <span class="chip-ext" style="font-size:9px;opacity:0.5;font-weight:700;">${extLabel}</span>
                    <svg class="chip-check" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" style="width:12px;height:12px;flex-shrink:0">
                        <polyline points="20 6 9 17 4 12"/>
                    </svg>
                </div>
            `;
        }).join('');
        
        // Add click events to chips
        dom.filterChipsContainer.querySelectorAll('.filter-chip').forEach(chip => {
            chip.addEventListener('click', () => {
                const filename = chip.dataset.file;
                const index = state.selectedFiles.indexOf(filename);
                if (index > -1) {
                    state.selectedFiles.splice(index, 1);
                    chip.classList.remove('active');
                } else {
                    state.selectedFiles.push(filename);
                    chip.classList.add('active');
                }
            });
        });
    }

    // ========================================================================
    // Ask Question
    // ========================================================================

    async function handleAsk() {
        const question = dom.questionInput.value.trim();
        if (!question || state.isLoading) return;

        hideError();
        state.isLoading = true;
        dom.btnAsk.classList.add('loading');
        dom.btnAsk.disabled = true;

        try {
            if (state.compareMode) {
                await handleCompare(question);
            } else {
                await handleSingleAsk(question);
            }
        } catch (e) {
            showError(e.message);
        } finally {
            state.isLoading = false;
            dom.btnAsk.classList.remove('loading');
            dom.btnAsk.disabled = false;
        }
    }

    async function handleSingleAsk(question) {
        showLoading(`Interrogation ${state.selectedVariant.toUpperCase()}…`, `Modèle: ${state.activeModel}`);

        try {
            const data = await apiPost('/api/ask', {
                question: question,
                variant: state.selectedVariant,
                selected_files: state.selectedFiles,
            });

            hideLoading();
            dom.emptyState.style.display = 'none';
            dom.compareResults.classList.remove('visible');

            // Save for export
            state._lastQuestion = question;
            state._lastResults = [{ variant: data.variant, answer: data.answer,
                                     chunks: data.chunks, metrics: data.metrics }];
            state._lastMode = 'single';
            showExportBar();

            renderSingleResult(data, question);
        } catch (e) {
            hideLoading();
            throw e;
        }
    }

    async function handleCompare(question) {
        const selected = [...state.compareVariants].filter(id =>
            state.variants.find(v => v.id === id && v.available)
        );
        if (selected.length < 1) {
            showError('Sélectionnez au moins une variante à comparer.');
            return;
        }
        showLoading(`Comparaison de ${selected.length} variante(s)…`, `Modèle: ${state.activeModel}`);

        try {
            const data = await apiPost('/api/compare', {
                question: question,
                variants: selected,
                selected_files: state.selectedFiles,
            });

            hideLoading();
            dom.emptyState.style.display = 'none';
            dom.resultsSection.classList.remove('visible');

            // Save for export
            state._lastQuestion = question;
            state._lastResults = data.results || [];
            state._lastMode = 'compare';
            showExportBar();

            renderCompareResults(data);
        } catch (e) {
            hideLoading();
            throw e;
        }
    }

    // ========================================================================
    // Render Single Result
    // ========================================================================

    function formatAnswerWithCitations(answerText) {
        let safeText = escapeHtml(answerText);
        
        // Convert bold and italic markdown-like syntax
        safeText = safeText.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
        safeText = safeText.replace(/\*(.*?)\*/g, '<em>$1</em>');
        
        // Convert newlines
        safeText = safeText.replace(/\n/g, '<br>');
        
        // Convert [1] or [Source 1] citations into active links
        safeText = safeText.replace(/\[(?:Source\s+)?(\d+)\]/gi, (match, num) => {
            return `<a href="#chunk-${num}" class="footnote-ref">[${num}]</a>`;
        });
        
        return safeText;
    }

    function renderSingleResult(data, question) {
        // Variant badge
        const vName = variantNames[data.variant] || data.variant.toUpperCase();
        dom.answerVariant.textContent = `${vName}`;
        dom.answerVariant.style.borderColor = variantColors[data.variant] || '#6366f1';
        dom.answerTime.textContent = `${data.metrics.total_time_ms.toFixed(0)} ms`;

        // Model tag (no emoji)
        if (dom.answerModelTag) {
            dom.answerModelTag.textContent = state.activeModel;
        }

        // Render answer with streaming effect
        const formatted = formatAnswerWithCitations(data.answer);
        streamAnswer(dom.answerText, formatted);

        // Quality Score
        computeAndShowQualityScore(data.answer, data.chunks, question || '');

        // Feedback
        state._lastFeedback = null;
        if (dom.feedbackUp)  dom.feedbackUp.classList.remove('active');
        if (dom.feedbackDown) dom.feedbackDown.classList.remove('active');
        if (dom.answerFeedback) dom.answerFeedback.style.display = 'flex';

        // Metrics
        renderMetrics(data.metrics);

        // Chunks with keyword highlight
        renderChunks(data.chunks, question);

        // Show results
        dom.resultsSection.classList.add('visible');
    }

    function streamAnswer(el, htmlContent) {
        // Instantly set HTML (streaming can be faked client-side since API is synchronous)
        // Show with a reveal animation
        el.style.opacity = '0';
        el.innerHTML = htmlContent + '<span class="streaming-cursor"></span>';
        // Fade in
        requestAnimationFrame(() => {
            el.style.transition = 'opacity 0.4s ease';
            el.style.opacity = '1';
            // Remove cursor after 1.5s
            setTimeout(() => {
                const cursor = el.querySelector('.streaming-cursor');
                if (cursor) cursor.remove();
            }, 1500);
        });
    }

    function computeAndShowQualityScore(answer, chunks, question) {
        if (!dom.qualityScoreBadge || !dom.qualityScoreText) return;
        if (!answer || !chunks || chunks.length === 0) {
            dom.qualityScoreBadge.style.display = 'none';
            return;
        }

        // Heuristic: check how many chunk keywords appear in the answer
        const answerLower = answer.toLowerCase();
        const questionWords = question.toLowerCase().split(/\s+/).filter(w => w.length > 3);

        // Count chunks that share content with the answer
        let coveredChunks = 0;
        chunks.forEach(chunk => {
            const chunkWords = (chunk.text || '').toLowerCase().split(/\s+/);
            const overlap = chunkWords.filter(w => w.length > 4 && answerLower.includes(w));
            if (overlap.length >= 3) coveredChunks++;
        });

        const coverage = chunks.length > 0 ? coveredChunks / chunks.length : 0;
        const hasQuestionWords = questionWords.filter(w => answerLower.includes(w)).length;
        const completeness = Math.min(answer.split(' ').length / 80, 1); // 80 words = full

        const score = Math.round((coverage * 40 + (hasQuestionWords / Math.max(questionWords.length, 1)) * 40 + completeness * 20));

        dom.qualityScoreBadge.style.display = 'flex';
        dom.qualityScoreBadge.className = 'quality-score-badge';

        if (score >= 65) {
            dom.qualityScoreBadge.classList.add('quality-high');
            dom.qualityScoreText.textContent = t('quality_excellent') + ` — ${score}%`;
        } else if (score >= 35) {
            dom.qualityScoreBadge.classList.add('quality-medium');
            dom.qualityScoreText.textContent = t('quality_good') + ` — ${score}%`;
        } else {
            dom.qualityScoreBadge.classList.add('quality-low');
            dom.qualityScoreText.textContent = t('quality_low') + ` — ${score}%`;
        }
    }

    function renderMetrics(metrics) {
        const items = [
            { label: 'BM25', value: metrics.bm25_time_ms, unit: 'ms' },
            { label: 'Dense', value: metrics.dense_time_ms, unit: 'ms' },
            { label: 'Retrieval', value: metrics.retrieval_time_ms, unit: 'ms' },
            { label: 'LLM', value: metrics.generation_time_ms, unit: 'ms' },
            { label: 'Total', value: metrics.total_time_ms, unit: 'ms' },
        ];

        const maxTime = Math.max(...items.map((i) => i.value || 0), 1);

        dom.metricsPanel.innerHTML = items
            .map((item) => {
                const val = item.value || 0;
                const pct = Math.min((val / maxTime) * 100, 100);
                const speed = val < 50 ? 'fast' : val < 500 ? 'medium' : 'slow';
                return `
                <div class="metric-card">
                    <div class="metric-label">${item.label}</div>
                    <div class="metric-value">${val.toFixed(1)}<span class="metric-unit"> ${item.unit}</span></div>
                    <div class="metric-bar">
                        <div class="metric-bar-fill ${speed}" style="width: ${pct}%"></div>
                    </div>
                </div>
            `;
            })
            .join('');
    }

    // Highlight question keywords inside chunk text
    function highlightChunkText(text, question) {
        if (!question || !text) return escapeHtml(text || '');
        const safeText = escapeHtml(text);
        const words = question.split(/\s+/).filter(w => w.length > 3);
        if (words.length === 0) return safeText;
        const pattern = new RegExp(`(${words.map(w => w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|')})`, 'gi');
        return safeText.replace(pattern, '<mark class="chunk-highlight-match">$1</mark>');
    }

    function renderChunks(chunks, question) {
        dom.sourcesCount.textContent = chunks.length;

        if (chunks.length === 0) {
            dom.chunksGrid.innerHTML = '<p style="color: var(--text-muted); padding: 16px;">Aucun chunk retrouvé</p>';
            return;
        }

        dom.chunksGrid.innerHTML = chunks
            .map(
                (chunk, i) => {
                    const rank = chunk.rank || i + 1;
                    const hasHybridMetrics = (chunk.bm25_rank !== undefined && chunk.bm25_rank !== null) ||
                                             (chunk.dense_rank !== undefined && chunk.dense_rank !== null);
                    const highlightedText = highlightChunkText(chunk.text || 'Texte non disponible', question);
                    return `
                    <div class="chunk-card" id="chunk-${rank}">
                        <div class="chunk-header">
                            <div class="chunk-rank">
                                <div class="chunk-rank-number">${rank}</div>
                                <span class="chunk-source">${escapeHtml(chunk.source_file)}</span>
                            </div>
                            <span class="chunk-score">Score: ${chunk.score.toFixed(4)}</span>
                        </div>
                        <div class="chunk-text" id="chunk-text-${i}">${highlightedText}</div>
                        ${chunk.text && chunk.text.length > 150 ? `<button class="chunk-expand" onclick="toggleChunk(${i})">Voir plus ▼</button>` : ''}
                        <div class="chunk-meta">
                            <span class="chunk-meta-tag">${chunk.method || '—'}</span>
                            <span class="chunk-meta-tag">p.${chunk.page || '?'}</span>
                            <span class="chunk-meta-tag">${chunk.source_type || '—'}</span>
                        </div>
                        ${hasHybridMetrics ? `
                        <div class="chunk-fusion-details">
                            <span class="fusion-inspect-btn" onclick="this.nextElementSibling.classList.toggle('show')">
                                Inspecter la Fusion Hybride
                            </span>
                            <div class="fusion-inspect-panel">
                                <div class="fusion-metric-row">
                                    <span class="fusion-metric-label">Recherche Lexicale (BM25) :</span>
                                    <span class="fusion-metric-value">
                                        ${chunk.bm25_rank ? `#${chunk.bm25_rank} (Score: ${chunk.bm25_score.toFixed(4)})` : '<span style="color:var(--text-muted)">Non trouvé</span>'}
                                    </span>
                                </div>
                                <div class="fusion-metric-row">
                                    <span class="fusion-metric-label">Recherche Sémantique (Dense) :</span>
                                    <span class="fusion-metric-value">
                                        ${chunk.dense_rank ? `#${chunk.dense_rank} (Score: ${chunk.dense_score.toFixed(4)})` : '<span style="color:var(--text-muted)">Non trouvé</span>'}
                                    </span>
                                </div>
                            </div>
                        </div>
                        ` : ''}
                    </div>
                `;
                }
            )
            .join('');
    }

    // ========================================================================
    // Render Compare Results
    // ========================================================================

    function renderCompareResults(data) {
        const results = data.results || [];

        // Cards
        dom.compareGrid.innerHTML = results
            .map((r) => {
                const vName = variantNames[r.variant] || r.variant.toUpperCase();
                const totalMs = r.metrics && r.metrics.total_time_ms ? r.metrics.total_time_ms.toFixed(0) : '—';

                return `
                <div class="compare-card" data-variant="${r.variant}">
                    <div class="compare-card-header">
                        <span class="compare-variant-name">${vName}</span>
                        <span class="compare-time">${totalMs} ms</span>
                    </div>
                    ${
                        r.error
                            ? `<div class="compare-error">❌ ${escapeHtml(r.error)}</div>`
                            : `<div class="compare-answer">${formatAnswerWithCitations(r.answer || 'Pas de réponse')}</div>`
                    }
                </div>
            `;
            })
            .join('');

        // Chart — latency comparison
        const validResults = results.filter((r) => !r.error && r.metrics);
        if (validResults.length > 0) {
            const maxTime = Math.max(...validResults.map((r) => r.metrics.total_time_ms || 0), 1);

            dom.chartBars.innerHTML = validResults
                .map((r) => {
                    const ms = r.metrics.total_time_ms || 0;
                    const pct = Math.min((ms / maxTime) * 100, 100);
                    return `
                    <div class="chart-bar-row">
                        <span class="chart-bar-label">${r.variant.toUpperCase()}</span>
                        <div class="chart-bar-container">
                            <div class="chart-bar-fill" data-variant="${r.variant}" style="width: ${pct}%">${ms.toFixed(0)} ms</div>
                        </div>
                    </div>
                `;
                })
                .join('');
        }

        dom.compareResults.classList.add('visible');
    }

    // ========================================================================
    // UI Helpers
    // ========================================================================

    function showLoading(text, subtext) {
        dom.loadingText.textContent = text || 'Chargement…';
        if (dom.loadingSubtext) dom.loadingSubtext.textContent = subtext || '';
        dom.loadingOverlay.classList.add('visible');
    }

    function hideLoading() {
        dom.loadingOverlay.classList.remove('visible');
    }

    function showError(message) {
        dom.errorMessage.textContent = message;
        dom.errorBanner.classList.add('visible');
    }

    function hideError() {
        dom.errorBanner.classList.remove('visible');
    }

    function escapeHtml(str) {
        if (!str) return '';
        const div = document.createElement('div');
        div.textContent = str;
        return div.innerHTML;
    }

    function formatNumber(num) {
        if (num >= 1000000) return (num / 1000000).toFixed(1) + 'M';
        if (num >= 1000) return (num / 1000).toFixed(1) + 'K';
        return String(num);
    }

    // Toast notification
    function showToast(message, type) {
        const existing = document.getElementById('toast-notification');
        if (existing) existing.remove();

        const toast = document.createElement('div');
        toast.id = 'toast-notification';
        toast.className = `toast toast-${type}`;
        toast.textContent = message;
        document.body.appendChild(toast);

        requestAnimationFrame(() => toast.classList.add('show'));
        setTimeout(() => {
            toast.classList.remove('show');
            setTimeout(() => toast.remove(), 300);
        }, 3000);
    }

    // ========================================================================
    // Corpus Management
    // ========================================================================

    function setupCorpusEventListeners() {
        // Toggle panel
        dom.corpusToggle.addEventListener('click', () => {
            state.corpusOpen = !state.corpusOpen;
            dom.corpusBody.style.display = state.corpusOpen ? 'block' : 'none';
            dom.corpusToggleArrow.textContent = state.corpusOpen ? '▲' : '▼';
            dom.corpusToggle.classList.toggle('open', state.corpusOpen);
            
            if (state.corpusOpen) {
                loadCorpusFiles();
                checkReindexStatus();
            }
        });

        // Drop zone file selection
        dom.dropZone.addEventListener('click', () => dom.uploadFile.click());

        dom.uploadFile.addEventListener('change', () => {
            const file = dom.uploadFile.files[0];
            if (file) {
                dom.selectedFileName.textContent = `Fichier : ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
                dom.selectedFileName.classList.add('active');
            } else {
                dom.selectedFileName.textContent = 'Aucun fichier sélectionné';
                dom.selectedFileName.classList.remove('active');
            }
        });

        // Drag & Drop
        dom.dropZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dom.dropZone.classList.add('dragover');
        });

        dom.dropZone.addEventListener('dragleave', () => {
            dom.dropZone.classList.remove('dragover');
        });

        dom.dropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            dom.dropZone.classList.remove('dragover');
            
            const file = e.dataTransfer.files[0];
            if (file) {
                dom.uploadFile.files = e.dataTransfer.files;
                dom.selectedFileName.textContent = `Fichier : ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
                dom.selectedFileName.classList.add('active');
            }
        });

        // Upload Submit
        dom.uploadForm.addEventListener('submit', (e) => {
            e.preventDefault();
            uploadCorpusFile();
        });

        // Refresh Files
        dom.btnRefreshFiles.addEventListener('click', () => {
            loadCorpusFiles();
        });

        // Reindex
        dom.btnReindex.addEventListener('click', () => {
            triggerReindex();
        });
    }

    async function loadCorpusFiles() {
        try {
            dom.filesListTbody.innerHTML = '<tr><td colspan="4" class="text-center text-muted">Chargement des fichiers...</td></tr>';
            const data = await apiGet('/api/corpus/files');
            
            if (!data.files || data.files.length === 0) {
                dom.filesListTbody.innerHTML = '<tr><td colspan="4" class="text-center text-muted">Aucun document dans le corpus.</td></tr>';
                return;
            }

            dom.filesListTbody.innerHTML = data.files.map(file => {
                const categoryNames = {
                    'cours': '📚 Cours',
                    'td': '📝 TD',
                    'examen': '🎓 Examen',
                    'général': '📄 Général'
                };
                const cat = categoryNames[file.type] || file.type;
                return `
                <tr>
                    <td class="file-name-cell" title="${escapeHtml(file.name)}">${escapeHtml(file.name)}</td>
                    <td><span class="file-tag ${file.type}">${cat}</span></td>
                    <td class="file-size-cell">${file.size_kb} KB</td>
                    <td>
                        <button class="btn-delete-file" data-path="${escapeHtml(file.path)}" title="Supprimer ce document">
                            Supprimer
                        </button>
                    </td>
                </tr>
                `;
            }).join('');

            // Add delete event handlers
            dom.filesListTbody.querySelectorAll('.btn-delete-file').forEach(btn => {
                btn.addEventListener('click', async (e) => {
                    e.stopPropagation();
                    const path = btn.dataset.path;
                    if (confirm(`Voulez-vous vraiment supprimer "${path}" du corpus ?`)) {
                        await deleteCorpusFile(path);
                    }
                });
            });
        } catch (e) {
            dom.filesListTbody.innerHTML = `<tr><td colspan="4" class="text-center text-error">❌ Erreur : ${escapeHtml(e.message)}</td></tr>`;
        }
    }

    async function uploadCorpusFile() {
        const fileInput = dom.uploadFile;
        const file = fileInput.files[0];
        if (!file) return;

        const formData = new FormData();
        formData.append('file', file);
        formData.append('doc_type', dom.uploadType.value);

        dom.btnUpload.disabled = true;
        dom.btnUpload.textContent = 'Importation en cours...';

        try {
            const response = await fetch('/api/corpus/upload', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                const err = await response.json();
                throw new Error(err.detail || response.statusText);
            }

            showToast('✅ Fichier importé avec succès', 'success');
            
            // Reset form
            dom.uploadForm.reset();
            dom.selectedFileName.textContent = 'Aucun fichier sélectionné';
            dom.selectedFileName.classList.remove('active');
            
            // Reload files and stats
            await loadCorpusFiles();
            await loadCorpusStats();
            await loadFilterFiles();
            await verifyIndexedFiles();
        } catch (e) {
            showToast(`❌ Erreur d'upload : ${e.message}`, 'error');
        } finally {
            dom.btnUpload.disabled = false;
            dom.btnUpload.textContent = 'Import le fichier';
        }
    }

    async function deleteCorpusFile(path) {
        try {
            const response = await fetch('/api/corpus/delete', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ path: path })
            });

            if (!response.ok) {
                const err = await response.json();
                throw new Error(err.detail || response.statusText);
            }

            showToast('🗑️ Fichier supprimé', 'success');
            await loadCorpusFiles();
            await loadCorpusStats();
            await loadFilterFiles();
            await verifyIndexedFiles();
        } catch (e) {
            showToast(`❌ Erreur de suppression : ${e.message}`, 'error');
        }
    }

    async function triggerReindex() {
        if (state.isReindexing) return;
        
        try {
            const data = await apiPost('/api/corpus/reindex', {});
            state.isReindexing = true;
            dom.btnReindex.disabled = true;
            dom.reindexStatusContainer.style.display = 'flex';
            dom.reindexStatusText.textContent = 'Lancement de l\'indexation...';
            showToast('⚡ Indexation lancée en arrière-plan', 'success');
            
            // Start polling
            pollReindexStatus();
        } catch (e) {
            showToast(`❌ Erreur de réindexation : ${e.message}`, 'error');
        }
    }

    async function checkReindexStatus() {
        try {
            const data = await apiGet('/api/corpus/reindex-status');
            if (data.status === 'running') {
                state.isReindexing = true;
                dom.btnReindex.disabled = true;
                dom.reindexStatusContainer.style.display = 'flex';
                dom.reindexStatusText.textContent = data.message || 'Indexation en cours...';
                pollReindexStatus();
            } else {
                state.isReindexing = false;
                dom.btnReindex.disabled = false;
                dom.reindexStatusContainer.style.display = 'none';
            }
        } catch (e) {
            console.error('Failed to check reindex status:', e);
        }
    }

    function pollReindexStatus() {
        const interval = setInterval(async () => {
            try {
                const data = await apiGet('/api/corpus/reindex-status');
                if (data.status === 'running') {
                    dom.reindexStatusText.textContent = data.message || 'Indexation en cours...';
                } else {
                    clearInterval(interval);
                    state.isReindexing = false;
                    dom.btnReindex.disabled = false;
                    dom.reindexStatusContainer.style.display = 'none';
                    
                    if (data.status === 'success') {
                        showToast(`✅ Indexation terminée en ${data.duration_seconds}s !`, 'success');
                        await loadCorpusStats();
                        await loadFilterFiles();
                        await verifyIndexedFiles();
                    } else if (data.status === 'error') {
                        showToast(`❌ Indexation échouée : ${data.message}`, 'error');
                    }
                }
            } catch (e) {
                clearInterval(interval);
                state.isReindexing = false;
                dom.btnReindex.disabled = false;
                dom.reindexStatusContainer.style.display = 'none';
                console.error('Error polling reindex status:', e);
            }
        }, 1500);
    }

    // Global function for chunk expand toggle
    window.toggleChunk = function (index) {
        const textEl = document.getElementById(`chunk-text-${index}`);
        const btn = textEl.nextElementSibling;
        if (textEl.classList.contains('expanded')) {
            textEl.classList.remove('expanded');
            if (btn) btn.textContent = 'Voir plus ▼';
        } else {
            textEl.classList.add('expanded');
            if (btn) btn.textContent = 'Voir moins ▲';
        }
    };

    // Global for retry Ollama button
    window.retryOllama = async function () {
        await Promise.allSettled([checkHealth(), loadModels()]);
    };

    // ========================================================================
    // Export Bar
    // ========================================================================

    window.showExportBar = function() {
        let bar = document.getElementById('export-bar');
        if (!bar) {
            bar = document.createElement('div');
            bar.id = 'export-bar';
            bar.style.cssText = [
                'position:fixed;bottom:0;left:0;right:0;z-index:900;',
                'background:linear-gradient(90deg,#1e1b4b,#1e293b);',
                'border-top:1px solid rgba(99,102,241,.35);',
                'padding:12px 24px;display:flex;align-items:center;gap:12px;',
                'flex-wrap:wrap;box-shadow:0 -4px 24px rgba(0,0,0,.4);',
            ].join('');

            bar.innerHTML = `
              <span style="color:#a78bfa;font-weight:600;font-size:.88rem;">
                ⬇️ Exporter les résultats
              </span>
              <span style="color:#64748b;font-size:.8rem;" id="export-mode-label"></span>
              <div style="display:flex;gap:8px;align-items:center;margin-left:auto;">
                <label style="color:#94a3b8;font-size:.8rem;">Format :</label>
                <select id="export-format-select" style="
                  background:#0f172a;color:#e2e8f0;border:1px solid #334155;
                  border-radius:6px;padding:5px 10px;font-size:.82rem;cursor:pointer;">
                  <option value="json">📦 JSON</option>
                  <option value="csv">📊 CSV</option>
                  <option value="markdown">📝 Markdown</option>
                </select>
                <button id="btn-download-export" style="
                  background:linear-gradient(135deg,#6366f1,#8b5cf6);color:#fff;
                  border:none;border-radius:8px;padding:7px 18px;font-size:.85rem;
                  font-weight:600;cursor:pointer;transition:opacity .2s;">
                  ⬇️ Télécharger
                </button>
                <button onclick="document.getElementById('export-bar').style.display='none'"
                  style="background:transparent;color:#64748b;border:none;font-size:1.1rem;
                  cursor:pointer;padding:4px 8px;">✕</button>
              </div>
            `;
            document.body.appendChild(bar);

            document.getElementById('btn-download-export').addEventListener('click', downloadExport);
        }

        const modeLabel = document.getElementById('export-mode-label');
        if (modeLabel) {
            const n = state._lastResults.length;
            modeLabel.textContent = state._lastMode === 'compare'
                ? `(comparaison ${n} variante${n > 1 ? 's' : ''})`
                : `(${state._lastResults[0]?.variant?.toUpperCase() || 'variante unique'})`;
        }
        bar.style.display = 'flex';
    };

    async function downloadExport() {
        const format = (document.getElementById('export-format-select')?.value || 'json');
        const btn = document.getElementById('btn-download-export');
        if (btn) { btn.disabled = true; btn.textContent = 'Téléchargement…'; }

        try {
            const response = await fetch('/api/export', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    format: format,
                    question: state._lastQuestion,
                    results: state._lastResults,
                }),
            });

            if (!response.ok) {
                const err = await response.json().catch(() => ({}));
                throw new Error(err.detail || response.statusText);
            }

            const blob = await response.blob();
            const cd = response.headers.get('Content-Disposition') || '';
            const fnMatch = cd.match(/filename=([^\s;]+)/);
            const filename = fnMatch ? fnMatch[1] : `rag_export.${format}`;

            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = filename;
            document.body.appendChild(a);
            a.click();
            a.remove();
            URL.revokeObjectURL(url);

            showToast(`✅ Export ${format.toUpperCase()} téléchargé`, 'success');
        } catch (e) {
            showToast(`❌ Erreur export : ${e.message}`, 'error');
        } finally {
            if (btn) { btn.disabled = false; btn.textContent = '⬇️ Télécharger'; }
        }
    }

    // ========================================================================
    // File Verification
    // ========================================================================

    async function verifyIndexedFiles() {
        try {
            const [filesData, statsData] = await Promise.all([
                apiGet('/api/corpus/files'),
                apiGet('/api/corpus/stats'),
            ]);

            const corpusFiles = (filesData.files || []).map(f => f.name);
            const indexedFiles = statsData.files || [];
            const notIndexed = corpusFiles.filter(f => !indexedFiles.includes(f));

            if (notIndexed.length > 0 && corpusFiles.length > 0) {
                const banner = document.getElementById('unindexed-warning');
                if (!banner) {
                    const warn = document.createElement('div');
                    warn.id = 'unindexed-warning';
                    warn.style.cssText = [
                        'background:rgba(245,158,11,.1);border:1px solid rgba(245,158,11,.4);',
                        'border-radius:10px;padding:10px 16px;margin:8px 0;',
                        'display:flex;align-items:center;gap:10px;font-size:.84rem;color:#fbbf24;',
                    ].join('');
                    warn.innerHTML = `
                      <span>⚠️</span>
                      <span><strong>لقد أضفت ${notIndexed.length} ملفات ولكن لم يتم فهرستها بعد — الـ LLM لن يتمكن من استخدامها. اضغط على 'Reconstruire l'Index'</strong><br>
                      <span style="font-size:.78rem;opacity:0.85;">(${notIndexed.length} fichier(s) ajouté(s) au corpus mais pas encore indexé(s) — le LLM ne les utilisera pas. Cliquez sur <strong>Reconstruire l'Index</strong> pour les indexer.)</span></span>
                      <button onclick="this.parentElement.remove()"
                        style="margin-left:auto;background:none;border:none;color:#fbbf24;
                        cursor:pointer;font-size:1rem;">✕</button>
                    `;
                    const filterSection = dom.documentFilterSection;
                    if (filterSection && filterSection.parentNode) {
                        filterSection.parentNode.insertBefore(warn, filterSection);
                    }
                }
            } else {
                const existing = document.getElementById('unindexed-warning');
                if (existing) existing.remove();
            }
        } catch (e) {
            // Silently ignore
        }
    }

    // ========================================================================
    // Start
    // ========================================================================

    document.addEventListener('DOMContentLoaded', async () => {
        await init();
        setTimeout(verifyIndexedFiles, 2000);
    });
})();

// ============================================================================
// Global functions (called from HTML inline handlers)
// ============================================================================

function submitFeedback(type) {
    const upBtn  = document.getElementById('feedback-up');
    const downBtn = document.getElementById('feedback-down');
    if (!upBtn || !downBtn) return;

    upBtn.classList.toggle('active', type === 'up');
    downBtn.classList.toggle('active', type === 'down');

    // Visual confirmation
    const label = document.querySelector('.feedback-label');
    if (label) {
        label.textContent = type === 'up' ? 'Merci pour votre retour !' : 'Merci, nous allons améliorer cela.';
        setTimeout(() => {
            if (label) label.setAttribute('data-i18n', 'feedback_label');
        }, 2500);
    }
}
