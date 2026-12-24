<script setup>
import { computed, onMounted, ref } from 'vue'
import { BarChart3, BookOpen, Database, Gauge, Thermometer } from 'lucide-vue-next'
import { getMetrics } from '../api/client'
import { SAMPLE_METRICS_FALLBACK } from '../data/samplePreview'
import { t } from '../i18n'
import UiTooltip from './UiTooltip.vue'

const metrics = ref(SAMPLE_METRICS_FALLBACK)
const loadedFromApi = ref(false)

onMounted(async () => {
  try {
    const data = await getMetrics()
    if (data && (data.preprocess || data.training || data.evaluation)) {
      metrics.value = {
        preprocess: data.preprocess || SAMPLE_METRICS_FALLBACK.preprocess,
        training: data.training || SAMPLE_METRICS_FALLBACK.training,
        evaluation: data.evaluation || SAMPLE_METRICS_FALLBACK.evaluation,
      }
      loadedFromApi.value = true
    }
  } catch {
    loadedFromApi.value = false
  }
})

const corpus = computed(() => metrics.value.preprocess?.corpus || {})
const training = computed(() => metrics.value.training || {})
const history = computed(() => training.value.history || {})
const evalData = computed(() => metrics.value.evaluation || {})

function buildLinePath(values, width, height, pad, maxVal) {
  if (!values || !values.length) return ''
  const plotW = width - pad * 2
  const plotH = height - pad * 2
  const step = values.length > 1 ? plotW / (values.length - 1) : 0
  return values
    .map((v, i) => {
      const x = pad + i * step
      const y = pad + plotH - (Math.min(maxVal, Math.max(0, v)) / maxVal) * plotH
      return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`
    })
    .join(' ')
}

const lossMax = computed(() => {
  const all = [...(history.value.train_loss || []), ...(history.value.val_loss || [])]
  return Math.max(0.3, ...all) * 1.12
})

const lossPaths = computed(() => ({
  train: buildLinePath(history.value.train_loss || [], 420, 190, 28, lossMax.value),
  val: buildLinePath(history.value.val_loss || [], 420, 190, 28, lossMax.value),
}))

const f1Paths = computed(() => ({
  train: buildLinePath(history.value.train_f1 || [], 420, 190, 28, 1.0),
  val: buildLinePath(history.value.val_f1 || [], 420, 190, 28, 1.0),
}))

const epochCount = computed(() => Math.max((history.value.train_loss || []).length, 1))

const retrievalMetricsList = computed(() => {
  const ret = evalData.value.retrieval || {}
  const keys = ['Recall@1', 'Recall@3', 'Recall@5', 'Recall@10', 'MRR@5', 'article_at_5']
  const labels = {
    'Recall@1': 'R@1',
    'Recall@3': 'R@3',
    'Recall@5': 'R@5',
    'Recall@10': 'R@10',
    'MRR@5': 'MRR@5',
    article_at_5: 'Art@5',
  }
  return keys.map((k) => ({
    label: labels[k],
    bm25: Number(ret.BM25?.[k] || 0),
    dense: Number(ret.Dense?.[k] || 0),
    hybrid: Number(ret.Hybrid?.[k] || 0),
  }))
})

const splits = computed(() => {
  const prep = metrics.value.preprocess || {}
  const makeBar = (obj) => {
    const train = Number(obj?.train || 0)
    const val = Number(obj?.val || 0)
    const test = Number(obj?.test || 0)
    const total = Math.max(train + val + test, 1)
    return {
      train,
      val,
      test,
      total,
      trainPct: (train / total) * 100,
      valPct: (val / total) * 100,
      testPct: (test / total) * 100,
    }
  }
  return {
    ret: makeBar(prep.retrieval_splits),
    nli: makeBar(prep.nli_splits),
  }
})
</script>

<template>
  <div class="space-y-6">
    <section class="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
      <UiTooltip :text="t.tips.valF1" position="top" class="block w-full">
        <div class="w-full rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div class="flex items-center justify-between">
            <span class="text-xs font-medium text-slate-600">{{ t.metrics.valF1 }}</span>
            <Gauge class="h-4 w-4 text-legal-900" aria-hidden="true" />
          </div>
          <div class="mt-2 tabular-nums text-2xl font-bold text-slate-900">
            {{ ((training.best_val_f1 || 0) * 100).toFixed(2) }}%
          </div>
          <div class="mt-1 text-xs text-slate-500">E5 + PhoBERT</div>
        </div>
      </UiTooltip>

      <UiTooltip :text="t.tips.temperature" position="top" class="block w-full">
        <div class="w-full rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div class="flex items-center justify-between">
            <span class="text-xs font-medium text-slate-600">{{ t.metrics.temperature }}</span>
            <Thermometer class="h-4 w-4 text-legal-900" aria-hidden="true" />
          </div>
          <div class="mt-2 tabular-nums text-2xl font-bold text-slate-900">
            {{ Number(training.temperature || 1).toFixed(4) }}
          </div>
          <div class="mt-1 text-xs text-slate-500">L-BFGS</div>
        </div>
      </UiTooltip>

      <UiTooltip :text="t.tips.corpusDocs" position="top" class="block w-full">
        <div class="w-full rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div class="flex items-center justify-between">
            <span class="text-xs font-medium text-slate-600">{{ t.metrics.corpusDocs }}</span>
            <BookOpen class="h-4 w-4 text-legal-900" aria-hidden="true" />
          </div>
          <div class="mt-2 tabular-nums text-2xl font-bold text-slate-900">
            {{ corpus.num_docs || 0 }}
          </div>
          <div class="mt-1 tabular-nums text-xs text-slate-500">
            {{ (corpus.num_articles || 0).toLocaleString() }} {{ t.metrics.articlesSuffix }}
          </div>
        </div>
      </UiTooltip>

      <UiTooltip :text="loadedFromApi ? t.tips.apiSource : t.tips.staticSource" position="top" class="block w-full">
        <div class="w-full rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div class="flex items-center justify-between">
            <span class="text-xs font-medium text-slate-600">{{ t.metrics.indexedChunks }}</span>
            <Database class="h-4 w-4 text-legal-900" aria-hidden="true" />
          </div>
          <div class="mt-2 tabular-nums text-2xl font-bold text-slate-900">
            {{ (corpus.num_indexed_chunks || 0).toLocaleString() }}
          </div>
          <div class="mt-1 text-xs text-slate-500">
            {{ loadedFromApi ? '/api/metrics' : 'JSON' }}
          </div>
        </div>
      </UiTooltip>
    </section>

    <section class="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-6">
      <div class="mb-5 flex flex-wrap items-center justify-between gap-2">
        <UiTooltip :text="t.tips.trainingCurves" position="right">
          <h3 class="inline-block text-base font-semibold text-slate-900 underline decoration-slate-300 decoration-dotted underline-offset-4">
            {{ t.metrics.trainingCurvesTitle }}
          </h3>
        </UiTooltip>
        <div class="flex items-center gap-4 text-xs text-slate-700">
          <span class="inline-flex items-center gap-1.5">
            <span class="h-2.5 w-2.5 rounded-full bg-legal-900" />
            {{ t.metrics.trainSeries }}
          </span>
          <span class="inline-flex items-center gap-1.5">
            <span class="h-2.5 w-2.5 rounded-full bg-emerald-600" />
            {{ t.metrics.valSeries }}
          </span>
        </div>
      </div>

      <div class="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div class="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
          <div class="mb-2 text-xs font-semibold text-slate-700">{{ t.metrics.lossLabel }}</div>
          <svg viewBox="0 0 420 190" class="w-full" role="img" :aria-label="t.metrics.lossLabel">
            <line v-for="g in 4" :key="g" x1="28" :y1="28 + ((g - 1) * 134) / 3" x2="392" :y2="28 + ((g - 1) * 134) / 3" stroke="#e2e8f0" stroke-width="1" />
            <path :d="lossPaths.train" fill="none" stroke="#1e3a8a" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round" />
            <path :d="lossPaths.val" fill="none" stroke="#059669" stroke-width="2.5" stroke-dasharray="5 4" stroke-linejoin="round" stroke-linecap="round" />
            <text
              v-for="ep in epochCount"
              :key="ep"
              :x="28 + ((ep - 1) * 364) / Math.max(epochCount - 1, 1)"
              y="180"
              text-anchor="middle"
              font-size="10"
              fill="#64748b"
            >
              E{{ ep }}
            </text>
          </svg>
        </div>

        <div class="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
          <div class="mb-2 text-xs font-semibold text-slate-700">{{ t.metrics.f1Label }}</div>
          <svg viewBox="0 0 420 190" class="w-full" role="img" :aria-label="t.metrics.f1Label">
            <line v-for="g in 4" :key="g" x1="28" :y1="28 + ((g - 1) * 134) / 3" x2="392" :y2="28 + ((g - 1) * 134) / 3" stroke="#e2e8f0" stroke-width="1" />
            <path :d="f1Paths.train" fill="none" stroke="#1e3a8a" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round" />
            <path :d="f1Paths.val" fill="none" stroke="#059669" stroke-width="2.5" stroke-dasharray="5 4" stroke-linejoin="round" stroke-linecap="round" />
            <text
              v-for="ep in epochCount"
              :key="ep"
              :x="28 + ((ep - 1) * 364) / Math.max(epochCount - 1, 1)"
              y="180"
              text-anchor="middle"
              font-size="10"
              fill="#64748b"
            >
              E{{ ep }}
            </text>
          </svg>
        </div>
      </div>
    </section>

    <div class="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <section class="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-6 lg:col-span-7">
        <div class="mb-4 flex flex-wrap items-center justify-between gap-2">
          <UiTooltip :text="t.tips.retrievalChart" position="right">
            <h3 class="inline-flex items-center gap-2 text-base font-semibold text-slate-900 underline decoration-slate-300 decoration-dotted underline-offset-4">
              <BarChart3 class="h-4 w-4 text-legal-900" aria-hidden="true" />
              {{ t.metrics.retrievalTitle }}
            </h3>
          </UiTooltip>
          <div class="flex flex-wrap items-center gap-3 text-[11px] font-medium text-slate-700">
            <span class="inline-flex items-center gap-1"><span class="h-2.5 w-2.5 rounded-sm bg-slate-800" />BM25</span>
            <span class="inline-flex items-center gap-1"><span class="h-2.5 w-2.5 rounded-sm bg-sky-500" />E5</span>
            <span class="inline-flex items-center gap-1"><span class="h-2.5 w-2.5 rounded-sm bg-legal-900" />RRF</span>
          </div>
        </div>

        <div class="space-y-4">
          <div v-for="m in retrievalMetricsList" :key="m.label" class="space-y-1.5">
            <div class="flex items-center justify-between text-xs font-medium text-slate-700">
              <span>{{ m.label }}</span>
              <span class="tabular-nums text-[11px] text-slate-500">
                {{ (m.bm25 * 100).toFixed(0) }}% / {{ (m.dense * 100).toFixed(0) }}% / {{ (m.hybrid * 100).toFixed(0) }}%
              </span>
            </div>
            <div class="space-y-1">
              <div class="h-2 w-full overflow-hidden rounded-full bg-slate-100">
                <div class="h-full rounded-full bg-slate-800" :style="{ width: `${m.bm25 * 100}%` }" />
              </div>
              <div class="h-2 w-full overflow-hidden rounded-full bg-slate-100">
                <div class="h-full rounded-full bg-sky-500" :style="{ width: `${m.dense * 100}%` }" />
              </div>
              <div class="h-2 w-full overflow-hidden rounded-full bg-slate-100">
                <div class="h-full rounded-full bg-legal-900" :style="{ width: `${m.hybrid * 100}%` }" />
              </div>
            </div>
          </div>
        </div>
      </section>

      <section class="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-6 lg:col-span-5">
        <UiTooltip :text="t.tips.splitsChart" position="top">
          <h3 class="inline-block text-base font-semibold text-slate-900 underline decoration-slate-300 decoration-dotted underline-offset-4">
            {{ t.metrics.splitsTitle }}
          </h3>
        </UiTooltip>

        <div class="mt-5 space-y-6">
          <div
            v-for="item in [
              { title: t.metrics.retrievalTask, data: splits.ret },
              { title: t.metrics.nliTask, data: splits.nli },
            ]"
            :key="item.title"
            class="space-y-2"
          >
            <div class="flex items-center justify-between text-xs font-semibold text-slate-800">
              <span>{{ item.title }}</span>
              <span class="tabular-nums text-slate-500">{{ item.data.total.toLocaleString() }}</span>
            </div>
            <div class="flex h-3.5 w-full overflow-hidden rounded-full bg-slate-100">
              <div class="bg-legal-900" :style="{ width: `${item.data.trainPct}%` }" />
              <div class="bg-emerald-600" :style="{ width: `${item.data.valPct}%` }" />
              <div class="bg-amber-500" :style="{ width: `${item.data.testPct}%` }" />
            </div>
            <div class="flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-600">
              <span class="tabular-nums">{{ t.metrics.train }}: {{ item.data.train.toLocaleString() }}</span>
              <span class="tabular-nums">{{ t.metrics.val }}: {{ item.data.val.toLocaleString() }}</span>
              <span class="tabular-nums">{{ t.metrics.test }}: {{ item.data.test.toLocaleString() }}</span>
            </div>
          </div>
        </div>
      </section>
    </div>
  </div>
</template>
