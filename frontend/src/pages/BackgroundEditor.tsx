import { useState, useEffect, useRef } from 'react';
import { ImagePlus, Loader2, Download, Sparkles } from 'lucide-react';
import ImageUploader from '../components/ImageUploader';
import ComparisonSlider from '../components/ComparisonSlider';
import {
  generateBackground,
  getJobStatus,
  UploadResponse,
  BackgroundEditResponse,
  getResultUrl,
  getUploadUrl,
  getErrorMessage,
} from '../services/api';

const EXAMPLE_PROMPTS = [
  'a modern office interior, soft daylight, photo',
  'a beautiful mountain landscape at golden hour, photo',
  'a professional photo studio backdrop, soft gradient lighting',
  'a tropical beach during sunset, photo',
  'a clean white product photography background',
];

const QUALITY = [
  { label: 'Fast', desc: 'Quickest preview', steps: 4 },
  { label: 'Balanced', desc: 'Recommended', steps: 6 },
  { label: 'High', desc: 'More detail, slower', steps: 8 },
];

const DEFAULT_NEGATIVE = 'blurry, low quality, distorted, text, watermark';

export default function BackgroundEditor() {
  const [uploadInfo, setUploadInfo] = useState<UploadResponse | null>(null);
  const [prompt, setPrompt] = useState('');
  const [negativePrompt, setNegativePrompt] = useState(DEFAULT_NEGATIVE);
  const [steps, setSteps] = useState(6);
  const guidance = 1.5; // backend maps this to each model's useful range
  const [seed, setSeed] = useState<number | ''>('');
  const [processing, setProcessing] = useState(false);
  const [progress, setProgress] = useState(0);
  const [stage, setStage] = useState('');
  const [elapsed, setElapsed] = useState(0);
  const [result, setResult] = useState<BackgroundEditResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const pollRef = useRef<number | null>(null);

  const handleUploaded = (info: UploadResponse) => {
    // A new image invalidates any previous result
    setUploadInfo(info);
    setResult(null);
    setError(null);
  };

  const stopPolling = () => {
    if (pollRef.current) {
      window.clearInterval(pollRef.current);
      pollRef.current = null;
    }
  };

  useEffect(() => stopPolling, []);

  const handleGenerate = async () => {
    if (!uploadInfo || !prompt.trim()) return;
    setProcessing(true);
    setError(null);
    setResult(null);
    setProgress(0);
    setElapsed(0);
    setStage('Starting...');
    stopPolling();

    try {
      const job = await generateBackground(
        uploadInfo.safe_filename,
        prompt,
        negativePrompt,
        steps,
        guidance,
        seed === '' ? undefined : seed
      );

      let consecutiveFailures = 0;
      pollRef.current = window.setInterval(async () => {
        try {
          const status = await getJobStatus(job.job_id);
          consecutiveFailures = 0;
          setProgress(status.progress * 100);
          if (status.stage) setStage(status.stage);
          if (status.elapsed_seconds != null) setElapsed(status.elapsed_seconds);

          if (status.status === 'completed' && status.result) {
            setResult(status.result);
            setProcessing(false);
            stopPolling();
          } else if (status.status === 'failed') {
            setError(status.error || 'Background generation failed.');
            setProcessing(false);
            stopPolling();
          }
        } catch (err) {
          consecutiveFailures += 1;
          // Job unknown (e.g. backend restarted) or backend unreachable for a while: give up
          const notFound = (err as { response?: { status?: number } })?.response?.status === 404;
          if (notFound || consecutiveFailures >= 5) {
            setError(notFound
              ? 'The generation job was lost (the backend may have restarted). Please try again.'
              : getErrorMessage(err, 'Lost connection to the backend while generating.'));
            setProcessing(false);
            stopPolling();
          }
        }
      }, 1500);
    } catch (err) {
      setError(getErrorMessage(err, 'Failed to start background generation.'));
      setProcessing(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-charcoal-800">AI Background Editor</h1>
        <p className="text-sm text-charcoal-500">
          Describe a new background. The subject is detected with U2Net, the background is generated with
          Stable Diffusion inpainting, and the original subject is placed back at full resolution.
        </p>
      </div>

      <ImageUploader onUploaded={handleUploaded} />

      {uploadInfo && (
        <div className="rounded-xl border border-charcoal-200 bg-white p-6">
          <div className="flex items-center gap-2 mb-4">
            <Sparkles size={18} className="text-charcoal-600" />
            <h2 className="font-medium text-charcoal-800">Generation Settings</h2>
          </div>

          <div className="space-y-4">
            <div>
              <label htmlFor="bg-prompt" className="text-sm font-medium text-charcoal-700">Background description</label>
              <textarea
                id="bg-prompt"
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                placeholder="Describe the new background, e.g. 'a sunny beach with palm trees, photo'"
                className="mt-2 w-full rounded-lg border border-charcoal-300 p-3 text-sm text-charcoal-800 focus:border-charcoal-500 focus:outline-none"
                rows={3}
                maxLength={500}
              />
              <div className="mt-2 flex flex-wrap gap-2">
                {EXAMPLE_PROMPTS.map((ex) => (
                  <button
                    key={ex}
                    type="button"
                    onClick={() => setPrompt(ex)}
                    className="rounded-full border border-charcoal-200 px-3 py-1 text-xs text-charcoal-600 hover:bg-charcoal-100"
                  >
                    {ex}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <label htmlFor="bg-negative" className="text-sm font-medium text-charcoal-700">Negative Prompt</label>
              <input
                id="bg-negative"
                type="text"
                value={negativePrompt}
                onChange={(e) => setNegativePrompt(e.target.value)}
                placeholder="What to avoid (e.g., blurry, low quality, distorted)"
                maxLength={500}
                className="mt-2 w-full rounded-lg border border-charcoal-300 p-2 text-sm text-charcoal-800 focus:border-charcoal-500 focus:outline-none"
              />
            </div>

            <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
              <div className="md:col-span-2">
                <p className="text-sm font-medium text-charcoal-700">Quality</p>
                <div className="mt-2 grid grid-cols-3 gap-2">
                  {QUALITY.map((q) => (
                    <button
                      key={q.steps}
                      type="button"
                      onClick={() => setSteps(q.steps)}
                      className={`rounded-lg border p-2 text-left ${
                        steps === q.steps ? 'border-charcoal-800 bg-charcoal-50' : 'border-charcoal-200 hover:border-charcoal-300'
                      }`}
                    >
                      <p className="text-sm font-medium text-charcoal-800">{q.label}</p>
                      <p className="text-xs text-charcoal-500">{q.desc}</p>
                    </button>
                  ))}
                </div>
              </div>
              <div>
                <label htmlFor="bg-seed" className="text-sm font-medium text-charcoal-700">Seed (optional)</label>
                <input
                  id="bg-seed"
                  type="number"
                  min={0}
                  value={seed}
                  onChange={(e) => setSeed(e.target.value === '' ? '' : Math.max(0, Math.floor(Number(e.target.value))))}
                  placeholder="Random"
                  className="mt-2 w-full rounded-lg border border-charcoal-300 p-2 text-sm"
                />
                <p className="mt-1 text-xs text-charcoal-400">Same seed + prompt = same result</p>
              </div>
            </div>
          </div>

          <button
            onClick={handleGenerate}
            disabled={processing || !prompt.trim()}
            className="mt-5 flex w-full items-center justify-center gap-2 rounded-lg bg-charcoal-800 px-4 py-3 text-sm font-medium text-white hover:bg-charcoal-700 disabled:opacity-50"
          >
            {processing ? (
              <><Loader2 size={16} className="animate-spin" /> Generating... {progress.toFixed(0)}%</>
            ) : (
              <><ImagePlus size={16} /> Generate Background</>
            )}
          </button>

          {processing && (
            <div className="mt-4 space-y-2">
              <div className="h-2 w-full overflow-hidden rounded-full bg-charcoal-100">
                <div
                  className="h-full rounded-full bg-charcoal-700 transition-all duration-700"
                  style={{ width: `${Math.max(3, progress)}%` }}
                />
              </div>
              <div className="flex justify-between text-xs text-charcoal-500">
                <span>{stage}</span>
                <span>{Math.round(elapsed)}s</span>
              </div>
              <p className="text-xs text-charcoal-400">
                On a CPU-only computer the first run downloads/loads the model and each image takes roughly
                1–3 minutes. Closing other programs (browser tabs, editors) to free memory makes it much faster.
              </p>
            </div>
          )}
        </div>
      )}

      {error && (
        <div className="rounded-lg bg-red-50 p-3 text-sm text-red-700">{error}</div>
      )}

      {result && uploadInfo && (
        <div className="space-y-4 rounded-xl border border-charcoal-200 bg-white p-6">
          <h2 className="font-medium text-charcoal-800">Generated Result</h2>
          <ComparisonSlider
            beforeImage={getUploadUrl(uploadInfo.safe_filename)}
            afterImage={getResultUrl(result.output_filename)}
            beforeLabel="Original"
            afterLabel="New background"
          />
          <div className="flex flex-wrap items-center gap-4 text-sm">
            <span className="text-charcoal-600">Time: {result.duration_seconds.toFixed(1)}s</span>
            <span className="text-charcoal-600">Model: <span className="font-mono text-xs">{result.model_used}</span></span>
            <a
              href={getResultUrl(result.output_filename)}
              download={result.output_filename}
              className="ml-auto flex items-center gap-2 rounded-lg bg-charcoal-800 px-4 py-2 text-white hover:bg-charcoal-700"
            >
              <Download size={16} /> Download
            </a>
          </div>
          {result.message && <p className="text-sm text-green-700">{result.message}</p>}
        </div>
      )}
    </div>
  );
}
