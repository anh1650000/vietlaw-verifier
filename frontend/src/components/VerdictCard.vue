<script setup>
import { computed, ref } from 'vue'
import {
  AlertTriangle,
  BookOpen,
  Calendar,
  CheckCircle2,
  ChevronDown,
  ExternalLink,
  FileText,
  Scale,
  ShieldAlert,
  XCircle,
} from 'lucide-vue-next'
import { resolveExternalDocUrl } from '../api/client'
import { t } from '../i18n'
import UiTooltip from './UiTooltip.vue'

const props = defineProps({
  result: {
    type: Object,
    required: true,
  },
  isSample: {
    type: Boolean,
    default: false,
  },
})

const emit = defineEmits(['open-source'])
const expandedClause = ref(null)

const tone = computed(() => {
  const rel = props.result.relation
  if (rel === 1) {
    return {
      label: t.value.verdict.supported,
      bannerCls: 'border-emerald-200 bg-emerald-50/70',
      badgeCls: 'bg-emerald-100 text-emerald-900 border-emerald-200',
      iconCls: 'text-emerald-700',
      icon: CheckCircle2,
    }
  }
  if (rel === 0) {
    return {
      label: t.value.verdict.refuted,
      bannerCls: 'border-rose-200 bg-rose-50/70',
      badgeCls: 'bg-rose-100 text-rose-900 border-rose-200',
      iconCls: 'text-rose-700',
      icon: XCircle,
    }
  }
  return {
    label: t.value.verdict.insufficient,
    bannerCls: 'border-amber-200 bg-amber-50/70',
    badgeCls: 'bg-amber-100 text-amber-900 border-amber-200',
    iconCls: 'text-amber-700',
    icon: AlertTriangle,
  }
})

const probBars = computed(() => {
  const probs = props.result.best?.probs || {}
  return [
    { key: 'Bác bỏ', val: probs['Bác bỏ'] ?? 0, barCls: 'bg-rose-600' },
    { key: 'Xác nhận', val: probs['Xác nhận'] ?? 0, barCls: 'bg-emerald-600' },
    { key: 'Trung lập', val: probs['Trung lập'] ?? 0, barCls: 'bg-amber-500' },
  ]
})

function hasExternalUrl(doc) {
  return Boolean(resolveExternalDocUrl(doc))
}

function clauseTone(rel) {
  if (rel === 1) return { icon: CheckCircle2, cls: 'text-emerald-700', bg: 'border-emerald-200 bg-emerald-50/50' }
  if (rel === 0) return { icon: XCircle, cls: 'text-rose-700', bg: 'border-rose-200 bg-rose-50/50' }
  return { icon: AlertTriangle, cls: 'text-amber-700', bg: 'border-amber-200 bg-amber-50/50' }
}

function toggleClause(idx) {
  expandedClause.value = expandedClause.value === idx ? null : idx
}
</script>

<template>
  <article class="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
    <div class="border-b p-5 sm:p-6" :class="tone.bannerCls">
      <div class="flex flex-wrap items-start justify-between gap-4">
        <div class="flex items-start gap-3">
          <component :is="tone.icon" class="mt-0.5 h-6 w-6 shrink-0" :class="tone.iconCls" aria-hidden="true" />
          <div class="min-w-0">
            <div class="flex flex-wrap items-center gap-2">
              <h3 class="text-lg font-semibold text-slate-900">{{ tone.label }}</h3>
              <span
                v-if="result.behavior"
                class="inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium"
                :class="tone.badgeCls"
              >
                {{ result.behavior }}
              </span>
              <UiTooltip v-if="isSample" :text="t.tips.sampleBadge" position="top">
                <span class="inline-flex items-center rounded-full border border-slate-300 bg-white px-2.5 py-0.5 text-xs font-medium text-slate-700">
                  {{ t.text.sampleBadge }}
                </span>
              </UiTooltip>
            </div>
            <p class="mt-2 text-sm leading-relaxed text-slate-800">
              {{ result.claim }}
            </p>
          </div>
        </div>

        <div class="flex flex-wrap items-center gap-2.5 text-xs text-slate-600">
          <span v-if="result.as_of" class="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1">
            <Calendar class="h-3.5 w-3.5 text-slate-500" aria-hidden="true" />
            <span class="tabular-nums">{{ result.as_of }}</span>
          </span>
          <UiTooltip v-if="result.best?.confidence !== undefined" :text="t.tips.confidence" position="left">
            <span class="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 font-medium text-slate-800">
              <Scale class="h-3.5 w-3.5 text-legal-900" aria-hidden="true" />
              <span class="tabular-nums">{{ t.verdict.nliConfidence }}: {{ (result.best.confidence * 100).toFixed(1) }}%</span>
            </span>
          </UiTooltip>
        </div>
      </div>

      <div v-if="result.proof || (result.reasons && result.reasons.length)" class="mt-3 space-y-1 text-sm text-slate-700">
        <p v-if="result.proof" class="font-medium">{{ result.proof }}</p>
        <p v-if="result.reasons && result.reasons.length">{{ result.reasons.join(' ') }}</p>
      </div>
    </div>

    <div class="space-y-6 p-5 sm:p-6">
      <section v-if="result.sub_results && result.sub_results.length > 1" class="space-y-3">
        <UiTooltip :text="t.tips.clauses" position="right">
          <h4 class="inline-block text-sm font-semibold text-slate-900 underline decoration-slate-300 decoration-dotted underline-offset-4">
            {{ t.verdict.clausesHeading }}
          </h4>
        </UiTooltip>

        <div class="space-y-2.5">
          <div
            v-for="(sr, idx) in result.sub_results"
            :key="idx"
            class="overflow-hidden rounded-xl border transition-colors duration-200"
            :class="clauseTone(sr.relation).bg"
          >
            <button
              type="button"
              class="flex w-full items-center justify-between gap-3 px-4 py-3 text-left"
              @click="toggleClause(idx)"
            >
              <div class="flex min-w-0 items-start gap-2.5">
                <component
                  :is="clauseTone(sr.relation).icon"
                  class="mt-0.5 h-4 w-4 shrink-0"
                  :class="clauseTone(sr.relation).cls"
                  aria-hidden="true"
                />
                <div class="min-w-0">
                  <span class="text-xs font-semibold text-slate-900">
                    #{{ idx + 1 }} · {{ sr.verdict }}
                  </span>
                  <p class="mt-0.5 text-sm text-slate-800">{{ sr.claim }}</p>
                </div>
              </div>
              <ChevronDown
                class="h-4 w-4 shrink-0 text-slate-500 transition-transform duration-200"
                :class="{ 'rotate-180': expandedClause === idx || (expandedClause === null && sr.relation === 0) }"
                aria-hidden="true"
              />
            </button>

            <div
              v-if="expandedClause === idx || (expandedClause === null && sr.relation === 0)"
              class="space-y-3 border-t border-slate-200/80 bg-white px-4 py-3.5"
            >
              <p v-if="sr.proof" class="text-sm text-slate-700">{{ sr.proof }}</p>
              <p v-else-if="sr.reasons?.length" class="text-sm text-slate-700">{{ sr.reasons.join(' ') }}</p>

              <button
                v-if="sr.source_document"
                type="button"
                :title="t.tips.openSource"
                class="flex w-full flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-left transition-colors duration-200 hover:border-legal-900/40 hover:bg-blue-50/40"
                @click="emit('open-source', sr.source_document)"
              >
                <div class="flex min-w-0 items-center gap-2.5">
                  <FileText class="h-4 w-4 shrink-0 text-legal-900" aria-hidden="true" />
                  <div class="min-w-0">
                    <div class="truncate text-xs font-semibold text-slate-900">
                      {{ sr.source_document.full_citation }}
                    </div>
                    <div class="truncate font-mono text-[11px] text-slate-600">
                      {{ sr.source_document.file_name }}
                    </div>
                  </div>
                </div>
                <span class="inline-flex shrink-0 items-center gap-1 text-xs font-semibold text-legal-900">
                  <span>{{ t.verdict.openSource }}</span>
                  <ExternalLink class="h-3.5 w-3.5" aria-hidden="true" />
                </span>
              </button>
            </div>
          </div>
        </div>
      </section>

      <div class="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div class="space-y-4 lg:col-span-7">
          <div class="flex items-center justify-between gap-2">
            <h4 class="text-xs font-semibold uppercase tracking-wide text-slate-600">
              {{ t.verdict.primaryCitation }}
            </h4>
            <UiTooltip
              v-if="result.source_document"
              :text="hasExternalUrl(result.source_document) ? t.tips.sourceLinked : t.tips.sourcePending"
              position="left"
            >
              <span
                class="inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium"
                :class="
                  hasExternalUrl(result.source_document)
                    ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                    : 'border-slate-200 bg-slate-100 text-slate-600'
                "
              >
                {{ hasExternalUrl(result.source_document) ? t.verdict.sourceLinked : t.verdict.sourcePending }}
              </span>
            </UiTooltip>
          </div>

          <button
            v-if="result.source_document"
            type="button"
            :title="t.tips.openSource"
            class="group block w-full rounded-xl border border-slate-200 bg-slate-50/70 p-4 text-left transition-colors duration-200 hover:border-legal-900/50 hover:bg-blue-50/30"
            @click="emit('open-source', result.source_document)"
          >
            <div class="flex items-start justify-between gap-3">
              <div class="flex min-w-0 items-start gap-2.5">
                <BookOpen class="mt-0.5 h-5 w-5 shrink-0 text-legal-900" aria-hidden="true" />
                <div class="min-w-0">
                  <div class="text-sm font-semibold text-slate-900 group-hover:text-legal-900">
                    {{ result.source_document.full_citation }}
                  </div>
                  <div class="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-600">
                    <span class="font-mono">{{ result.source_document.file_name }}</span>
                    <span v-if="result.source_document.domain">{{ result.source_document.domain }}</span>
                    <span v-if="result.source_document.year" class="tabular-nums">
                      {{ t.verdict.yearTag }} {{ result.source_document.year }}
                    </span>
                  </div>
                </div>
              </div>
              <span
                class="inline-flex shrink-0 items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-legal-900 transition-colors duration-200 group-hover:border-legal-900/40"
              >
                <span class="hidden sm:inline">{{ t.verdict.openSource }}</span>
                <ExternalLink class="h-3.5 w-3.5" aria-hidden="true" />
              </span>
            </div>

            <p class="mt-3 line-clamp-3 border-t border-slate-200/80 pt-3 text-sm leading-relaxed text-slate-700">
              {{ result.best?.content || result.source_document.excerpt }}
            </p>
          </button>

          <div v-if="result.best?.matched" class="space-y-2">
            <div class="text-xs font-medium text-slate-600">{{ t.verdict.matchedKeywords }}</div>
            <div class="flex flex-wrap gap-1.5">
              <span
                v-for="kw in result.best.matched.slice(0, 12)"
                :key="kw"
                class="rounded-md border border-slate-200 bg-slate-100 px-2 py-0.5 text-xs text-slate-700"
              >
                {{ kw }}
              </span>
              <span v-if="!result.best.matched.length" class="text-xs italic text-slate-500">
                {{ t.verdict.semanticOnly }}
              </span>
            </div>
          </div>
        </div>

        <div class="space-y-4 lg:col-span-5">
          <div class="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
            <div class="mb-3 flex items-center justify-between">
              <h4 class="text-xs font-semibold uppercase tracking-wide text-slate-600">
                {{ t.verdict.nliDistribution }}
              </h4>
              <UiTooltip :text="t.tips.calibrated" position="left">
                <span class="text-[11px] text-slate-500 underline decoration-slate-300 decoration-dotted underline-offset-2">
                  {{ t.verdict.calibratedTag }}
                </span>
              </UiTooltip>
            </div>

            <div class="space-y-3">
              <div v-for="bar in probBars" :key="bar.key">
                <div class="mb-1 flex items-center justify-between text-xs">
                  <span class="font-medium text-slate-700">{{ t.verdict.nliLabels[bar.key] }}</span>
                  <span class="tabular-nums font-semibold text-slate-900">{{ (bar.val * 100).toFixed(1) }}%</span>
                </div>
                <div class="h-2.5 w-full overflow-hidden rounded-full bg-slate-200">
                  <div
                    class="h-full rounded-full transition-all duration-300"
                    :class="bar.barCls"
                    :style="{ width: `${Math.max(0, Math.min(100, bar.val * 100))}%` }"
                  />
                </div>
              </div>
            </div>

            <div
              v-if="result.best && (result.best.bm25_score !== undefined || result.best.faiss_score !== undefined)"
              class="mt-4 grid grid-cols-3 gap-2 border-t border-slate-200 pt-3 text-center"
            >
              <div>
                <div class="text-[11px] text-slate-500">RRF</div>
                <div class="tabular-nums text-xs font-semibold text-slate-900">
                  {{ Number(result.best.rrf_score || 0).toFixed(4) }}
                </div>
              </div>
              <div>
                <div class="text-[11px] text-slate-500">BM25</div>
                <div class="tabular-nums text-xs font-semibold text-slate-900">
                  {{ Number(result.best.bm25_score || 0).toFixed(2) }}
                </div>
              </div>
              <div>
                <div class="text-[11px] text-slate-500">E5</div>
                <div class="tabular-nums text-xs font-semibold text-slate-900">
                  {{ Number(result.best.faiss_score || 0).toFixed(3) }}
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      <div class="grid grid-cols-1 gap-3 md:grid-cols-2">
        <details class="rounded-xl border border-slate-200 bg-white px-4 py-3">
          <summary :title="t.tips.conditions" class="flex items-center justify-between text-xs font-semibold text-slate-800">
            <span>{{ t.verdict.conditions }} · {{ result.conditions?.length || 0 }}</span>
          </summary>
          <p class="mt-2 whitespace-pre-wrap text-xs leading-relaxed text-slate-600">
            {{ result.conditions?.length ? result.conditions.join('\n• ') : t.verdict.noDataFound }}
          </p>
        </details>

        <details class="rounded-xl border border-slate-200 bg-white px-4 py-3">
          <summary :title="t.tips.exceptions" class="flex items-center justify-between text-xs font-semibold text-slate-800">
            <span class="inline-flex items-center gap-1.5">
              <ShieldAlert class="h-3.5 w-3.5 text-amber-700" aria-hidden="true" />
              {{ t.verdict.exceptions }} · {{ result.exceptions?.length || 0 }}
            </span>
          </summary>
          <p class="mt-2 whitespace-pre-wrap text-xs leading-relaxed text-slate-600">
            {{ result.exceptions?.length ? result.exceptions.join('\n• ') : t.verdict.noDataFound }}
          </p>
        </details>
      </div>

      <section v-if="result.alternatives && result.alternatives.length > 1" class="space-y-2.5 border-t border-slate-200 pt-5">
        <h4 class="text-xs font-semibold uppercase tracking-wide text-slate-600">
          {{ t.verdict.alternatives }}
        </h4>
        <div class="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
          <button
            v-for="(alt, idx) in result.alternatives.slice(1)"
            :key="idx"
            type="button"
            :title="t.tips.openSource"
            class="flex items-start justify-between gap-2.5 rounded-xl border border-slate-200 bg-white p-3.5 text-left transition-colors duration-200 hover:border-legal-900/40 hover:bg-slate-50"
            @click="emit('open-source', alt.source_document || result.source_document)"
          >
            <div class="min-w-0">
              <div class="truncate text-xs font-semibold text-slate-900">
                {{ alt.full_citation }}
              </div>
              <p class="mt-1 line-clamp-2 text-xs text-slate-600">
                {{ alt.content }}
              </p>
            </div>
            <ExternalLink class="mt-0.5 h-3.5 w-3.5 shrink-0 text-legal-900" aria-hidden="true" />
          </button>
        </div>
      </section>
    </div>
  </article>
</template>
