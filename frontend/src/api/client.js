const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/+$/, '')

async function handleResponse(res) {
  let payload = null
  try {
    payload = await res.json()
  } catch {
    payload = null
  }
  if (!res.ok) {
    const err = new Error(payload?.detail || `HTTP ${res.status}`)
    err.status = res.status
    err.payload = payload
    throw err
  }
  return payload
}

export async function getHealth() {
  const res = await fetch(`${API_BASE}/api/health`)
  return handleResponse(res)
}

export async function getMetrics() {
  const res = await fetch(`${API_BASE}/api/metrics`)
  return handleResponse(res)
}

export async function verifyText({ text, top_k = 5, alpha_dense = 0.25, as_of = null, max_claims = 5 }) {
  const res = await fetch(`${API_BASE}/api/verify/text`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      text,
      top_k,
      alpha_dense,
      as_of: as_of || null,
      max_claims,
    }),
  })
  return handleResponse(res)
}

export async function extractOcr(file) {
  const form = new FormData()
  form.append('file', file)
  const res = await fetch(`${API_BASE}/api/ocr/extract`, {
    method: 'POST',
    body: form,
  })
  return handleResponse(res)
}

export async function verifyImage({ file, extra_caption = '', override_claim = '', top_k = 5, alpha_dense = 0.25, as_of = null }) {
  const form = new FormData()
  form.append('file', file)
  form.append('extra_caption', extra_caption)
  form.append('override_claim', override_claim)
  form.append('top_k', String(top_k))
  form.append('alpha_dense', String(alpha_dense))
  if (as_of) form.append('as_of', as_of)
  const res = await fetch(`${API_BASE}/api/verify/image`, {
    method: 'POST',
    body: form,
  })
  return handleResponse(res)
}

export function resolveExternalDocUrl(sourceDoc) {
  if (!sourceDoc) return null
  if (sourceDoc.external_url) return sourceDoc.external_url
  const base = (import.meta.env.VITE_EXTERNAL_DOC_BASE_URL || '').trim().replace(/\/+$/, '')
  if (base && sourceDoc.file_name) {
    return `${base}/${sourceDoc.file_name}`
  }
  return null
}
