import { useState } from 'react';
import { Scissors, Loader2, Download } from 'lucide-react';
import ImageUploader from '../components/ImageUploader';
import { removeBackground, UploadResponse, SegmentationResponse, getResultUrl, getErrorMessage } from '../services/api';

export default function BackgroundRemoval() {
  const [uploadInfo, setUploadInfo] = useState<UploadResponse | null>(null);
  const [threshold, setThreshold] = useState(0.5);
  const [edgeRefinement, setEdgeRefinement] = useState(true);
  const [processing, setProcessing] = useState(false);
  const [result, setResult] = useState<SegmentationResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleUploaded = (info: UploadResponse) => {
    // A new image invalidates any previous result
    setUploadInfo(info);
    setResult(null);
    setError(null);
  };

  const handleProcess = async () => {
    if (!uploadInfo) return;
    setProcessing(true);
    setError(null);
    setResult(null);
    try {
      const res = await removeBackground(uploadInfo.safe_filename, threshold, edgeRefinement);
      setResult(res);
    } catch (err) {
      setError(getErrorMessage(err, 'Background removal failed.'));
    } finally {
      setProcessing(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-charcoal-800">Background Removal</h1>
        <p className="text-sm text-charcoal-500">U-Net-based foreground segmentation with transparent PNG output.</p>
      </div>

      <ImageUploader onUploaded={handleUploaded} />

      {uploadInfo && (
        <div className="rounded-xl border border-charcoal-200 bg-white p-6">
          <div className="flex items-center gap-2 mb-4">
            <Scissors size={18} className="text-charcoal-600" />
            <h2 className="font-medium text-charcoal-800">Segmentation Settings</h2>
          </div>

          <div className="space-y-4">
            <div>
              <label className="text-sm font-medium text-charcoal-700">Mask Threshold: {threshold.toFixed(2)}</label>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                className="mt-2 w-full"
              />
              <p className="mt-1 text-xs text-charcoal-400">Lower values include more pixels as foreground; higher values are more selective.</p>
            </div>

            <div>
              <label className="flex items-center gap-2 text-sm font-medium text-charcoal-700">
                <input
                  type="checkbox"
                  checked={edgeRefinement}
                  onChange={(e) => setEdgeRefinement(e.target.checked)}
                  className="rounded"
                />
                Edge Refinement (smooth alpha edges)
              </label>
            </div>
          </div>

          <button
            onClick={handleProcess}
            disabled={processing}
            className="mt-5 flex w-full items-center justify-center gap-2 rounded-lg bg-charcoal-800 px-4 py-3 text-sm font-medium text-white hover:bg-charcoal-700 disabled:opacity-50"
          >
            {processing ? (
              <><Loader2 size={16} className="animate-spin" /> Processing...</>
            ) : (
              <><Scissors size={16} /> Remove Background</>
            )}
          </button>
        </div>
      )}

      {error && (
        <div className="rounded-lg bg-red-50 p-3 text-sm text-red-700">{error}</div>
      )}

      {result && result.success && (
        <div className="space-y-6">
          {/* Transparent result */}
          <div className="rounded-xl border border-charcoal-200 bg-white p-6">
            <h2 className="mb-4 font-medium text-charcoal-800">Result</h2>
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              {/* Transparent image */}
              <div>
                <p className="mb-2 text-xs text-charcoal-500">Transparent Background</p>
                <div
                  className="overflow-hidden rounded-lg border border-charcoal-200"
                  style={{
                    backgroundImage: 'linear-gradient(45deg, #e0e0e0 25%, transparent 25%), linear-gradient(-45deg, #e0e0e0 25%, transparent 25%), linear-gradient(45deg, transparent 75%, #e0e0e0 75%), linear-gradient(-45deg, transparent 75%, #e0e0e0 75%)',
                    backgroundSize: '16px 16px',
                    backgroundPosition: '0 0, 0 8px, 8px -8px, -8px 0px',
                  }}
                >
                  <img
                    src={getResultUrl(result.transparent_filename)}
                    alt="Transparent"
                    className="mx-auto max-h-64 object-contain"
                    loading="lazy"
                  />
                </div>
                <a
                  href={getResultUrl(result.transparent_filename)}
                  download={result.transparent_filename}
                  className="mt-2 flex items-center justify-center gap-2 rounded-lg border border-charcoal-300 px-3 py-2 text-sm text-charcoal-700 hover:bg-charcoal-50"
                >
                  <Download size={14} /> PNG (Transparent)
                </a>
              </div>

              {/* Mask */}
              <div>
                <p className="mb-2 text-xs text-charcoal-500">Segmentation Mask</p>
                <div className="overflow-hidden rounded-lg border border-charcoal-200">
                  <img
                    src={getResultUrl(result.mask_filename)}
                    alt="Mask"
                    className="mx-auto max-h-64 object-contain"
                    loading="lazy"
                  />
                </div>
                <a
                  href={getResultUrl(result.mask_filename)}
                  download={result.mask_filename}
                  className="mt-2 flex items-center justify-center gap-2 rounded-lg border border-charcoal-300 px-3 py-2 text-sm text-charcoal-700 hover:bg-charcoal-50"
                >
                  <Download size={14} /> Mask
                </a>
              </div>
            </div>

            <div className="mt-4 flex flex-wrap gap-4 rounded-lg bg-charcoal-50 p-3 text-sm">
              <span className="text-charcoal-600">Model: <span className="font-mono text-xs">{result.model_used}</span></span>
              <span className="text-charcoal-600">Time: {result.duration_seconds.toFixed(2)}s</span>
            </div>

            {result.message && (
              <p className="mt-3 text-sm text-charcoal-500">{result.message}</p>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
