import { useState } from 'react';
import { Wand2, Loader2 } from 'lucide-react';
import ImageUploader from '../components/ImageUploader';
import ComparisonSlider from '../components/ComparisonSlider';
import ResultDisplay from '../components/ResultDisplay';
import {
  superResolution,
  denoise,
  restore,
  UploadResponse,
  ProcessingResponse,
  getResultUrl,
  getUploadUrl,
  getErrorMessage,
  SRModel,
} from '../services/api';
import { useElapsed } from '../hooks/useElapsed';

type Operation = 'super_resolution' | 'denoise' | 'restore';

// Output size presets: a scale factor, or a target size for the longer side
const SIZE_PRESETS = [
  { key: 'x2', label: '2×', desc: 'Double size', scale: 2, target: null },
  { key: 'x4', label: '4×', desc: 'Quadruple size', scale: 4, target: null },
  { key: 'fhd', label: 'Full HD', desc: '1920 px long side', scale: 4, target: 1920 },
  { key: '4k', label: '4K UHD', desc: '3840 px long side', scale: 4, target: 3840 },
] as const;
type SizeKey = (typeof SIZE_PRESETS)[number]['key'];

const MODELS: { key: SRModel; label: string; desc: string }[] = [
  { key: 'auto', label: 'Auto (recommended)', desc: 'SwinIR for small images, Real-ESRGAN for larger ones' },
  { key: 'realesrgan', label: 'Real-ESRGAN', desc: 'fast AI upscaler for real-world photos' },
  { key: 'swinir', label: 'SwinIR', desc: 'transformer model; slow on CPU, small images only' },
];

const OPERATIONS: { key: Operation; label: string; desc: string }[] = [
  { key: 'super_resolution', label: 'Super-Resolution', desc: 'Upscale to HD / 4K' },
  { key: 'denoise', label: 'Denoise', desc: 'Remove noise' },
  { key: 'restore', label: 'Restore', desc: 'JPEG artifact removal' },
];

export default function Enhancement() {
  const [uploadInfo, setUploadInfo] = useState<UploadResponse | null>(null);
  const [operation, setOperation] = useState<Operation>('super_resolution');
  const [sizeKey, setSizeKey] = useState<SizeKey>('4k');
  const [srModel, setSrModel] = useState<SRModel>('auto');
  const [noiseLevel, setNoiseLevel] = useState(15);
  const [processing, setProcessing] = useState(false);
  const [result, setResult] = useState<ProcessingResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const elapsed = useElapsed(processing);

  const longSide = uploadInfo ? Math.max(uploadInfo.width, uploadInfo.height) : 0;
  const isDisabled = (p: (typeof SIZE_PRESETS)[number]) => p.target !== null && longSide >= p.target;

  const handleUploaded = (info: UploadResponse) => {
    // A new image invalidates any previous result
    setUploadInfo(info);
    setResult(null);
    setError(null);
    // Pick a sensible default size for the new image
    const big = Math.max(info.width, info.height);
    setSizeKey(big < 3840 ? '4k' : 'x2');
  };

  const handleProcess = async () => {
    if (!uploadInfo) return;
    setProcessing(true);
    setError(null);
    setResult(null);
    try {
      let res: ProcessingResponse;
      if (operation === 'super_resolution') {
        const preset = SIZE_PRESETS.find((p) => p.key === sizeKey)!;
        res = await superResolution(uploadInfo.safe_filename, {
          scale: preset.scale,
          targetLongSide: preset.target,
          model: srModel,
        });
      } else if (operation === 'denoise') {
        res = await denoise(uploadInfo.safe_filename, noiseLevel);
      } else {
        res = await restore(uploadInfo.safe_filename);
      }
      setResult(res);
    } catch (err) {
      setError(getErrorMessage(err, 'Processing failed.'));
    } finally {
      setProcessing(false);
    }
  };

  const preset = SIZE_PRESETS.find((p) => p.key === sizeKey)!;
  const factor = preset.target ? preset.target / (longSide || 1) : preset.scale;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-charcoal-800">Image Enhancement</h1>
        <p className="text-sm text-charcoal-500">
          AI super-resolution (SwinIR / Real-ESRGAN) up to 4K, denoising, and JPEG restoration.
        </p>
      </div>

      <ImageUploader onUploaded={handleUploaded} />

      {uploadInfo && (
        <div className="rounded-xl border border-charcoal-200 bg-white p-6">
          <div className="flex items-center gap-2 mb-4">
            <Wand2 size={18} className="text-charcoal-600" />
            <h2 className="font-medium text-charcoal-800">Enhancement Options</h2>
          </div>

          <div className="grid grid-cols-3 gap-3">
            {OPERATIONS.map((op) => (
              <button
                key={op.key}
                type="button"
                onClick={() => setOperation(op.key)}
                className={`rounded-lg border p-3 text-left transition-colors ${
                  operation === op.key
                    ? 'border-charcoal-800 bg-charcoal-50'
                    : 'border-charcoal-200 hover:border-charcoal-300'
                }`}
              >
                <p className="text-sm font-medium text-charcoal-800">{op.label}</p>
                <p className="text-xs text-charcoal-500">{op.desc}</p>
              </button>
            ))}
          </div>

          <div className="mt-4">
            {operation === 'super_resolution' && (
              <div className="space-y-4">
                <div>
                  <p className="text-sm font-medium text-charcoal-700">Output size</p>
                  <div className="mt-2 grid grid-cols-2 gap-2 md:grid-cols-4">
                    {SIZE_PRESETS.map((p) => (
                      <button
                        key={p.key}
                        type="button"
                        disabled={isDisabled(p)}
                        onClick={() => setSizeKey(p.key)}
                        className={`rounded-lg border p-2 text-left transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${
                          sizeKey === p.key ? 'border-charcoal-800 bg-charcoal-50' : 'border-charcoal-200 hover:border-charcoal-300'
                        }`}
                      >
                        <p className="text-sm font-medium text-charcoal-800">{p.label}</p>
                        <p className="text-xs text-charcoal-500">{isDisabled(p) ? 'Image is already this large' : p.desc}</p>
                      </button>
                    ))}
                  </div>
                  <p className="mt-2 text-xs text-charcoal-500">
                    Output: {Math.round(uploadInfo.width * factor)} × {Math.round(uploadInfo.height * factor)} px
                    {' '}({factor.toFixed(1)}× enlargement)
                    {factor > 4 && ' — beyond ~4× the AI cannot invent real detail, so very small images will look soft at 4K.'}
                  </p>
                </div>
                <div>
                  <label htmlFor="sr-model" className="text-sm font-medium text-charcoal-700">AI model</label>
                  <select
                    id="sr-model"
                    value={srModel}
                    onChange={(e) => setSrModel(e.target.value as SRModel)}
                    className="mt-2 w-full rounded-lg border border-charcoal-300 p-2 text-sm text-charcoal-800"
                  >
                    {MODELS.map((m) => (
                      <option key={m.key} value={m.key}>{m.label} — {m.desc}</option>
                    ))}
                  </select>
                </div>
              </div>
            )}
            {operation === 'denoise' && (
              <div>
                <label htmlFor="noise-range" className="text-sm font-medium text-charcoal-700">Noise Level: {noiseLevel}</label>
                <input
                  id="noise-range"
                  type="range"
                  min={5}
                  max={55}
                  step={5}
                  value={noiseLevel}
                  onChange={(e) => setNoiseLevel(Number(e.target.value))}
                  className="mt-2 w-full"
                  aria-label={`Noise level: ${noiseLevel}`}
                />
              </div>
            )}
          </div>

          <button
            onClick={handleProcess}
            disabled={processing}
            className="mt-5 flex w-full items-center justify-center gap-2 rounded-lg bg-charcoal-800 px-4 py-3 text-sm font-medium text-white hover:bg-charcoal-700 disabled:opacity-50"
          >
            {processing ? (
              <><Loader2 size={16} className="animate-spin" /> Processing... {elapsed}s (AI models can take up to a minute on CPU)</>
            ) : (
              <><Wand2 size={16} /> Enhance Image</>
            )}
          </button>
        </div>
      )}

      {error && (
        <div className="rounded-lg bg-red-50 p-3 text-sm text-red-700">{error}</div>
      )}

      {result && uploadInfo && (
        <div className="space-y-6">
          <div>
            <h2 className="mb-1 font-medium text-charcoal-800">Before & After Comparison</h2>
            <p className="mb-3 text-xs text-charcoal-500">
              Drag the handle. Download the result to view it at full {result.output_width} × {result.output_height} px resolution.
            </p>
            <ComparisonSlider
              beforeImage={getUploadUrl(uploadInfo.safe_filename)}
              afterImage={getResultUrl(result.output_filename)}
              beforeLabel={`Original ${result.original_width}×${result.original_height}`}
              afterLabel={`Enhanced ${result.output_width}×${result.output_height}`}
            />
          </div>
          <ResultDisplay
            outputFilename={result.output_filename}
            outputUrl={result.output_url}
            durationSeconds={result.duration_seconds}
            modelUsed={result.model_used}
            originalWidth={result.original_width}
            originalHeight={result.original_height}
            outputWidth={result.output_width}
            outputHeight={result.output_height}
            message={result.message}
          />
        </div>
      )}
    </div>
  );
}
