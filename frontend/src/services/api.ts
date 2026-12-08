import axios from 'axios';

// Use relative URLs so all requests go through the Vite proxy to the backend.
// This avoids CORS issues when the frontend and backend run on different ports.
const api = axios.create({
  baseURL: '',
  timeout: 30000,
});

// Model inference can be slow on CPU, so processing calls get a longer timeout.
const PROCESSING_TIMEOUT_MS = 10 * 60 * 1000;

/**
 * Turn an API/network error into a readable message. FastAPI returns `detail`
 * as a string for HTTP errors but as an array of objects for validation (422)
 * errors, which cannot be rendered directly by React.
 */
export function getErrorMessage(err: unknown, fallback: string): string {
  if (axios.isAxiosError(err)) {
    const detail = (err.response?.data as { detail?: unknown } | undefined)?.detail;
    if (typeof detail === 'string' && detail) return detail;
    if (Array.isArray(detail) && detail.length > 0) {
      return detail
        .map((d) => {
          const item = d as { loc?: unknown[]; msg?: string };
          const field = Array.isArray(item.loc) ? item.loc.filter((l) => l !== 'body').join('.') : '';
          return field ? `${field}: ${item.msg ?? 'invalid value'}` : item.msg ?? 'Invalid request';
        })
        .join('; ');
    }
    if (err.code === 'ECONNABORTED') return 'The request timed out. Try a smaller image.';
    if (!err.response) return 'Cannot reach the backend server. Is it running on port 8000?';
  }
  return fallback;
}

// ---- Types ----

export interface UploadResponse {
  filename: string;
  safe_filename: string;
  width: number;
  height: number;
  size_bytes: number;
  message: string;
}

export interface ProcessingResponse {
  success: boolean;
  operation: string;
  output_filename: string;
  output_url: string;
  duration_seconds: number;
  original_width: number;
  original_height: number;
  output_width: number;
  output_height: number;
  model_used: string;
  parameters: Record<string, unknown>;
  message: string;
}

export interface SegmentationResponse {
  success: boolean;
  operation: string;
  mask_filename: string;
  mask_url: string;
  transparent_filename: string;
  transparent_url: string;
  duration_seconds: number;
  model_used: string;
  dice: number | null;
  iou: number | null;
  message: string;
}

export interface BackgroundEditResponse {
  success: boolean;
  operation: string;
  output_filename: string;
  output_url: string;
  duration_seconds: number;
  model_used: string;
  prompt: string;
  message: string;
}

export interface JobResponse {
  job_id: string;
  status: string;
  message: string;
}

export interface JobStatusResponse {
  job_id: string;
  status: string;
  progress: number;
  stage: string | null;
  elapsed_seconds: number | null;
  result: BackgroundEditResponse | null;
  error: string | null;
}

export interface HistoryItem {
  id: number;
  original_filename: string;
  safe_filename: string;
  upload_timestamp: string | null;
  operation: string;
  model_used: string | null;
  parameters: Record<string, unknown> | null;
  duration_seconds: number | null;
  output_filename: string | null;
  output_path: string | null;
  status: string;
  error_message: string | null;
  original_width: number | null;
  original_height: number | null;
  output_width: number | null;
  output_height: number | null;
}

export interface HistoryListResponse {
  items: HistoryItem[];
  total: number;
}

export interface ModelInfo {
  name: string;
  task: string;
  loaded: boolean;
  device: string;
  description: string;
}

export interface ModelsResponse {
  models: ModelInfo[];
  device: string;
  cuda_available: boolean;
}

export interface HealthResponse {
  status: string;
  version: string;
  device: string;
  cuda_available: boolean;
}

// ---- API calls ----

export async function uploadImage(file: File): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append('file', file);
  const response = await api.post<UploadResponse>('/api/v1/images/upload', formData, {
    timeout: 120000,
  });
  return response.data;
}

export type SRModel = 'auto' | 'swinir' | 'realesrgan';

export async function superResolution(
  filename: string,
  options: { scale?: number; targetLongSide?: number | null; model?: SRModel; tileSize?: number } = {}
): Promise<ProcessingResponse> {
  const response = await api.post<ProcessingResponse>('/api/v1/enhance/super-resolution', {
    filename,
    scale: options.scale ?? 4,
    target_long_side: options.targetLongSide ?? null,
    model: options.model ?? 'auto',
    tile_size: options.tileSize ?? null,
  }, { timeout: PROCESSING_TIMEOUT_MS });
  return response.data;
}

export async function denoise(filename: string, noiseLevel: number = 15): Promise<ProcessingResponse> {
  const response = await api.post<ProcessingResponse>('/api/v1/enhance/denoise', {
    filename,
    noise_level: noiseLevel,
  }, { timeout: PROCESSING_TIMEOUT_MS });
  return response.data;
}

export async function restore(filename: string): Promise<ProcessingResponse> {
  const response = await api.post<ProcessingResponse>('/api/v1/enhance/restore', { filename }, {
    timeout: PROCESSING_TIMEOUT_MS,
  });
  return response.data;
}

export async function segmentImage(filename: string, threshold: number = 0.5): Promise<SegmentationResponse> {
  const response = await api.post<SegmentationResponse>('/api/v1/segment', { filename, threshold }, {
    timeout: PROCESSING_TIMEOUT_MS,
  });
  return response.data;
}

export async function removeBackground(filename: string, threshold: number = 0.5, edgeRefinement: boolean = true): Promise<SegmentationResponse> {
  const response = await api.post<SegmentationResponse>('/api/v1/background/remove', {
    filename,
    threshold,
    edge_refinement: edgeRefinement,
  }, { timeout: PROCESSING_TIMEOUT_MS });
  return response.data;
}

export async function generateBackground(
  filename: string,
  prompt: string,
  negativePrompt: string = '',
  numInferenceSteps: number = 20,
  guidanceScale: number = 7.5,
  seed?: number
): Promise<JobResponse> {
  const response = await api.post<JobResponse>('/api/v1/background/generate', {
    filename,
    prompt,
    negative_prompt: negativePrompt,
    num_inference_steps: numInferenceSteps,
    guidance_scale: guidanceScale,
    seed: seed ?? null,
  });
  return response.data;
}

export async function getJobStatus(jobId: string): Promise<JobStatusResponse> {
  const response = await api.get<JobStatusResponse>(`/api/v1/background/status/${jobId}`);
  return response.data;
}

export async function runPipeline(req: {
  filename: string;
  do_enhance: boolean;
  do_segment: boolean;
  do_background_edit: boolean;
  enhance_scale: number;
  threshold: number;
  bg_prompt: string;
  bg_negative_prompt: string;
  bg_steps: number;
  bg_guidance_scale: number;
}): Promise<ProcessingResponse> {
  const response = await api.post<ProcessingResponse>('/api/v1/pipeline/process', req, {
    timeout: PROCESSING_TIMEOUT_MS,
  });
  return response.data;
}

export async function getHistory(skip: number = 0, limit: number = 50): Promise<HistoryListResponse> {
  const response = await api.get<HistoryListResponse>(`/api/v1/history?skip=${skip}&limit=${limit}`);
  return response.data;
}

export async function deleteHistory(id: number): Promise<void> {
  await api.delete(`/api/v1/history/${id}`);
}

export async function getModels(): Promise<ModelsResponse> {
  const response = await api.get<ModelsResponse>('/api/v1/models');
  return response.data;
}

export async function getHealth(): Promise<HealthResponse> {
  const response = await api.get<HealthResponse>('/api/v1/health');
  return response.data;
}

export function getResultUrl(filename: string): string {
  return `/api/v1/results/${encodeURIComponent(filename)}`;
}

export function getUploadUrl(filename: string): string {
  return `/api/v1/uploads/${encodeURIComponent(filename)}`;
}
