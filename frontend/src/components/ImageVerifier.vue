<script setup>
import { onBeforeUnmount, ref } from 'vue'
import {
  AlertCircle,
  AlertTriangle,
  FileScan,
  Image as ImageIcon,
  Loader2,
  Search,
  Sparkles,
  Upload,
} from 'lucide-vue-next'
import { extractOcr, verifyImage } from '../api/client'
import { buildSampleImageResponse } from '../data/samplePreview'
import { t } from '../i18n'
import UiTooltip from './UiTooltip.vue'
import VerdictCard from './VerdictCard.vue'

const emit = defineEmits(['open-source'])

const fileInput = ref(null)
const selectedFile = ref(null)
const previewUrl = ref('')
const dragActive = ref(false)

const ocrText = ref('')
const extraCaption = ref('')
const ocrMeta = ref(null)
const visualCues = ref(null)

const extracting = ref(false)
const verifying = ref(false)
const errorMsg = ref('')
const result = ref(null)
const isSample = ref(false)

function setFile(file) {
  if (!file) return
  if (previewUrl.value) URL.revokeObjectURL(previewUrl.value)
  selectedFile.value = file
  previewUrl.value = URL.createObjectURL(file)
  errorMsg.value = ''
  result.value = null
  ocrMeta.value = null
  visualCues.value = null
  ocrText.value = ''
  isSample.value = false
}

function onFileChange(e) {
  const f = e.target.files?.[0]
  if (f) setFile(f)
}

function onDrop(e) {
  dragActive.value = false
  const f = e.dataTransfer?.files?.[0]
  if (f) setFile(f)
}

async function runOcr() {
  if (!selectedFile.value) return
  extracting.value = true
  errorMsg.value = ''
  try {
    const data = await extractOcr(selectedFile.value)
    ocrMeta.value = data.ocr
    visualCues.value = data.visual_cues
    ocrText.value = data.ocr?.clean_claim || data.ocr?.raw_text || ''
  } catch (err) {
    errorMsg.value = err?.message || 'OCR failed'
  } finally {
    extracting.value = false
  }
}

async function runVerify() {
  if (!selectedFile.value) return
  verifying.value = true
  errorMsg.value = ''
  isSample.value = false
  try {
    const data = await verifyImage({
      file: selectedFile.value,
      extra_caption: extraCaption.value,
      override_claim: ocrText.value,
    })
    ocrMeta.value = data.ocr
    visualCues.value = data.visual_cues
    result.value = data.result
  } catch (err) {
    errorMsg.value = err?.message || 'Image verification failed'
  } finally {
    verifying.value = false
  }
}

function loadSample() {
  errorMsg.value = ''
  const sample = buildSampleImageResponse()
  ocrMeta.value = sample.ocr
  visualCues.value = sample.visual_cues
  ocrText.value = sample.ocr.clean_claim
  result.value = sample.result
  isSample.value = true
}

onBeforeUnmount(() => {
  if (previewUrl.value) URL.revokeObjectURL(previewUrl.value)
})
</script>

<template>
  <div class="space-y-6">
    <section class="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-6">
      <div class="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div class="lg:col-span-5">
          <input
            ref="fileInput"
            type="file"
            accept="image/png,image/jpeg,image/webp"
            class="sr-only"
            @change="onFileChange"
          />

          <div
            class="flex min-h-[240px] flex-col items-center justify-center rounded-xl border-2 border-dashed p-5 text-center transition-colors duration-200"
            :class="
              dragActive
                ? 'border-legal-900 bg-blue-50/60'
                : 'border-slate-300 bg-slate-50/70 hover:border-slate-400'
            "
            @dragover.prevent="dragActive = true"
            @dragleave.prevent="dragActive = false"
            @drop.prevent="onDrop"
          >
            <img
              v-if="previewUrl"
              :src="previewUrl"
              alt="Xem trước ảnh tải lên"
              class="max-h-60 w-auto rounded-lg border border-slate-200 object-contain"
            />
            <template v-else>
              <div class="mb-3 flex h-12 w-12 items-center justify-center rounded-xl border border-slate-200 bg-white">
                <Upload class="h-5 w-5 text-legal-900" aria-hidden="true" />
              </div>
              <p class="text-sm font-medium text-slate-800">{{ t.image.dropTitle }}</p>
              <p class="mt-1 text-xs text-slate-500">{{ t.image.dropHint }}</p>
            </template>

            <button
              type="button"
              class="mt-4 inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-1.5 text-xs font-medium text-slate-800 transition-colors duration-200 hover:bg-slate-100"
              @click="fileInput?.click()"
            >
              <ImageIcon class="h-3.5 w-3.5" aria-hidden="true" />
              <span>{{ previewUrl ? t.image.replaceBtn : t.image.pickBtn }}</span>
            </button>
          </div>
        </div>

        <div class="flex flex-col justify-between gap-4 lg:col-span-7">
          <div class="space-y-4">
            <div v-if="ocrMeta || visualCues" class="grid grid-cols-3 gap-2.5">
              <UiTooltip :text="t.tips.ocrConfidence" position="top" class="block w-full">
                <div class="w-full rounded-xl border border-slate-200 bg-slate-50 p-3">
                  <div class="text-[11px] text-slate-500">{{ t.image.confidence }}</div>
                  <div class="mt-0.5 tabular-nums text-base font-semibold text-slate-900">
                    {{ Math.round((ocrMeta?.avg_confidence || 0) * 100) }}%
                  </div>
                </div>
              </UiTooltip>

              <UiTooltip :text="t.tips.redXScore" position="top" class="block w-full">
                <div class="w-full rounded-xl border border-slate-200 bg-slate-50 p-3">
                  <div class="text-[11px] text-slate-500">{{ t.image.redXScore }}</div>
                  <div class="mt-0.5 tabular-nums text-base font-semibold text-slate-900">
                    {{ Math.round((visualCues?.has_red_cross_x || 0) * 100) }}%
                  </div>
                </div>
              </UiTooltip>

              <UiTooltip :text="t.tips.ocrMode" position="top" class="block w-full">
                <div class="w-full rounded-xl border border-slate-200 bg-slate-50 p-3">
                  <div class="text-[11px] text-slate-500">{{ t.image.ocrMode }}</div>
                  <div class="mt-0.5 truncate font-mono text-xs font-semibold text-slate-900">
                    {{ ocrMeta?.pass_used || '—' }}
                  </div>
                </div>
              </UiTooltip>
            </div>

            <div
              v-if="visualCues && visualCues.has_red_cross_x >= 0.45"
              class="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-900"
            >
              <AlertTriangle class="mt-0.5 h-4 w-4 shrink-0 text-amber-700" aria-hidden="true" />
              <span>{{ t.image.redXWarning }}</span>
            </div>

            <div>
              <UiTooltip :text="t.tips.ocrText" position="top">
                <label for="ocr-text-area" class="mb-1.5 inline-block text-xs font-semibold text-slate-800 underline decoration-slate-300 decoration-dotted underline-offset-4">
                  {{ t.image.ocrTextLabel }}
                </label>
              </UiTooltip>
              <textarea
                id="ocr-text-area"
                v-model="ocrText"
                rows="3"
                class="w-full resize-y rounded-xl border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400"
                :placeholder="t.image.ocrPlaceholder"
              />
            </div>

            <div>
              <UiTooltip :text="t.tips.caption" position="top">
                <label for="caption-input" class="mb-1.5 inline-block text-xs font-semibold text-slate-800 underline decoration-slate-300 decoration-dotted underline-offset-4">
                  {{ t.image.captionLabel }}
                </label>
              </UiTooltip>
              <input
                id="caption-input"
                v-model="extraCaption"
                type="text"
                class="w-full rounded-xl border border-slate-300 bg-white px-3.5 py-2 text-sm text-slate-900 placeholder:text-slate-400"
                :placeholder="t.image.captionPlaceholder"
              />
            </div>
          </div>

          <div class="flex flex-wrap items-center gap-2.5 pt-1">
            <UiTooltip :text="t.tips.extractOcr" position="top">
              <button
                type="button"
                :disabled="!selectedFile || extracting"
                class="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-800 transition-colors duration-200 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-60"
                @click="runOcr"
              >
                <Loader2 v-if="extracting" class="h-4 w-4 animate-spin" aria-hidden="true" />
                <FileScan v-else class="h-4 w-4 text-legal-900" aria-hidden="true" />
                <span>{{ extracting ? t.image.extracting : t.image.extractBtn }}</span>
              </button>
            </UiTooltip>

            <UiTooltip :text="t.tips.verifyImage" position="top">
              <button
                type="button"
                :disabled="!selectedFile || verifying"
                class="inline-flex items-center gap-1.5 rounded-xl bg-legal-900 px-4 py-2 text-sm font-semibold text-white transition-colors duration-200 hover:bg-legal-800 disabled:cursor-not-allowed disabled:opacity-60"
                @click="runVerify"
              >
                <Loader2 v-if="verifying" class="h-4 w-4 animate-spin" aria-hidden="true" />
                <Search v-else class="h-4 w-4" aria-hidden="true" />
                <span>{{ verifying ? t.image.verifying : t.image.verifyBtn }}</span>
              </button>
            </UiTooltip>

            <UiTooltip :text="t.tips.samplePreview" position="top">
              <button
                type="button"
                class="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2 text-xs font-medium text-slate-700 transition-colors duration-200 hover:bg-slate-100"
                @click="loadSample"
              >
                <Sparkles class="h-3.5 w-3.5 text-legal-900" aria-hidden="true" />
                <span>{{ t.image.previewBtn }}</span>
              </button>
            </UiTooltip>
          </div>
        </div>
      </div>

      <div
        v-if="errorMsg"
        class="mt-4 flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-900"
        role="alert"
      >
        <AlertCircle class="mt-0.5 h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
        <span class="text-xs leading-relaxed">{{ errorMsg }}</span>
      </div>
    </section>

    <VerdictCard
      v-if="result"
      :result="result"
      :is-sample="isSample"
      @open-source="(doc) => emit('open-source', doc)"
    />
  </div>
</template>
