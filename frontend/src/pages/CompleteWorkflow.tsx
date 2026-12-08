import { useState } from 'react';
import { Workflow, Loader2, Download, CheckCircle2 } from 'lucide-react';
import ImageUploader from '../components/ImageUploader';
import { useElapsed } from '../hooks/useElapsed';
import { runPipeline, UploadResponse, ProcessingResponse, getResultUrl, getErrorMessage } from '../services/api';

export default function CompleteWorkflow() {
  const [uploadInfo, setUploadInfo] = useState<UploadResponse | null>(null);
  const [doEnhance, setDoEnhance] = useState(true);
  const [doSegment, setDoSegment] = useState(true);
  const [doBgEdit, setDoBgEdit] = useState(false);
  const [enhanceScale, setEnhanceScale] = useState(2);
  const [threshold, setThreshold] = useState(0.5);
  const [bgPrompt, setBgPrompt] = useState('');
  const [bgNegativePrompt, setBgNegativePrompt] = useState('');
  const [bgSteps, setBgSteps] = useState(6);
  const [bgGuidance, setBgGuidance] = useState(1.5);
  const [processing, setProcessing] = useState(false);
  const [result, setResult] = useState<ProcessingResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const elapsed = useElapsed(processing);

  const handleUploaded = (info: UploadResponse) => {
    // A new image invalidates any previous result
    setUploadInfo(info);
    setResult(null);
    setError(null);
  };

  const handleProcess = async () => {
    if (!uploadInfo) return;
    if (!doEnhance && !doSegment && !doBgEdit) {
      setError('Select at least one pipeline step.');
      return;
    }
    if (doBgEdit && !bgPrompt.trim()) {
      setError('Please enter a background prompt when background editing is enabled.');
      return;
    }
    setProcessing(true);
    setError(null);
    setResult(null);
    try {
      const res = await runPipeline({
        filename: uploadInfo.safe_filename,
        do_enhance: doEnhance,
        do_segment: doSegment,
        do_background_edit: doBgEdit,
        enhance_scale: enhanceScale,
        threshold,
        bg_prompt: bgPrompt,
        bg_negative_prompt: bgNegativePrompt,
        bg_steps: bgSteps,
        bg_guidance_scale: bgGuidance,
      });
      setResult(res);
    } catch (err) {
      setError(getErrorMessage(err, 'Pipeline failed.'));
    } finally {
      setProcessing(false);
    }
  };

  const steps = [
    { active: doEnhance, label: '1. SwinIR Enhancement' },
    { active: doSegment, label: '2. U-Net Segmentation' },
    { active: doBgEdit, label: '3. Stable Diffusion Background' },
  ];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-charcoal-800">Complete Workflow</h1>
        <p className="text-sm text-charcoal-500">
          Run the full pipeline: enhancement, segmentation, and optional background replacement.
        </p>
      </div>

      <ImageUploader onUploaded={handleUploaded} />

      {uploadInfo && (
        <div className="rounded-xl border border-charcoal-200 bg-white p-6">
          <div className="flex items-center gap-2 mb-4">
            <Workflow size={18} className="text-charcoal-600" />
            <h2 className="font-medium text-charcoal-800">Pipeline Configuration</h2>
          </div>

          {/* Step indicators */}
          <div className="mb-4 flex gap-2">
            {steps.map((step) => (
              <div
                key={step.label}
                className={`flex items-center gap-2 rounded-lg px-3 py-2 text-sm ${
                  step.active ? 'bg-charcoal-100 text-charcoal-700' : 'text-charcoal-400 line-through'
                }`}
              >
                {step.active && <CheckCircle2 size={14} className="text-green-600" />}
                {step.label}
              </div>
            ))}
          </div>

          {/* Checkboxes */}
          <div className="space-y-3">
            <label className="flex items-center gap-2 text-sm">
              <input type="checkbox" checked={doEnhance} onChange={(e) => setDoEnhance(e.target.checked)} className="rounded" />
              <span className="font-medium text-charcoal-700">Apply SwinIR Enhancement</span>
            </label>

            {doEnhance && (
              <div className="ml-6">
                <label className="text-xs text-charcoal-600">Scale: {enhanceScale}x</label>
                <input type="range" min={2} max={4} step={2} value={enhanceScale} onChange={(e) => setEnhanceScale(Number(e.target.value))} className="w-full" />
              </div>
            )}

            <label className="flex items-center gap-2 text-sm">
              <input type="checkbox" checked={doSegment} onChange={(e) => setDoSegment(e.target.checked)} className="rounded" />
              <span className="font-medium text-charcoal-700">Apply U-Net Segmentation</span>
            </label>

            {doSegment && (
              <div className="ml-6">
                <label className="text-xs text-charcoal-600">Threshold: {threshold.toFixed(2)}</label>
                <input type="range" min={0} max={1} step={0.05} value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} className="w-full" />
              </div>
            )}

            <label className="flex items-center gap-2 text-sm">
              <input type="checkbox" checked={doBgEdit} onChange={(e) => setDoBgEdit(e.target.checked)} className="rounded" />
              <span className="font-medium text-charcoal-700">Apply Stable Diffusion Background</span>
            </label>

            {doBgEdit && (
              <div className="ml-6 space-y-3">
                <div>
                  <label className="text-xs text-charcoal-600">Background Prompt</label>
                  <input
                    type="text"
                    value={bgPrompt}
                    onChange={(e) => setBgPrompt(e.target.value)}
                    placeholder="e.g., a modern office interior"
                    className="mt-1 w-full rounded-lg border border-charcoal-300 p-2 text-sm"
                  />
                </div>
                <div>
                  <label className="text-xs text-charcoal-600">Negative Prompt</label>
                  <input
                    type="text"
                    value={bgNegativePrompt}
                    onChange={(e) => setBgNegativePrompt(e.target.value)}
                    placeholder="What to avoid"
                    className="mt-1 w-full rounded-lg border border-charcoal-300 p-2 text-sm"
                  />
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="text-xs text-charcoal-600">Steps: {bgSteps}</label>
                    <input type="range" min={2} max={8} value={bgSteps} onChange={(e) => setBgSteps(Number(e.target.value))} className="w-full" />
                  </div>
                  <div>
                    <label className="text-xs text-charcoal-600">Guidance: {bgGuidance.toFixed(1)}</label>
                    <input type="range" min={1} max={2} step={0.1} value={bgGuidance} onChange={(e) => setBgGuidance(Number(e.target.value))} className="w-full" />
                  </div>
                </div>
              </div>
            )}
          </div>

          <button
            onClick={handleProcess}
            disabled={processing}
            className="mt-5 flex w-full items-center justify-center gap-2 rounded-lg bg-charcoal-800 px-4 py-3 text-sm font-medium text-white hover:bg-charcoal-700 disabled:opacity-50"
          >
            {processing ? (
              <><Loader2 size={16} className="animate-spin" /> Running pipeline... {elapsed}s</>
            ) : (
              <><Workflow size={16} /> Run Pipeline</>
            )}
          </button>
        </div>
      )}

      {error && <div className="rounded-lg bg-red-50 p-3 text-sm text-red-700">{error}</div>}

      {result && (
        <div className="rounded-xl border border-charcoal-200 bg-white p-6">
          <h2 className="mb-4 font-medium text-charcoal-800">Pipeline Result</h2>
          <img
            src={getResultUrl(result.output_filename)}
            alt="Result"
            className="mx-auto rounded-lg border border-charcoal-200 object-contain"
            style={{ maxHeight: '400px' }}
            loading="lazy"
          />
          <div className="mt-4 flex flex-wrap items-center gap-4 text-sm">
            <span className="text-charcoal-600">Time: {result.duration_seconds.toFixed(2)}s</span>
            <span className="text-charcoal-600">Model: <span className="font-mono text-xs">{result.model_used}</span></span>
            <span className="text-charcoal-600">{result.output_width} x {result.output_height}px</span>
            <a
              href={getResultUrl(result.output_filename)}
              download={result.output_filename}
              className="ml-auto flex items-center gap-2 rounded-lg bg-charcoal-800 px-4 py-2 text-white hover:bg-charcoal-700"
            >
              <Download size={16} /> Download
            </a>
          </div>
          {result.message && <p className="mt-2 text-sm text-green-700">{result.message}</p>}
        </div>
      )}
    </div>
  );
}
