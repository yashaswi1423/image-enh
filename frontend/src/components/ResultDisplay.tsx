import { Download, Clock, Cpu, Image as ImageIcon } from 'lucide-react';
import { getResultUrl } from '../services/api';

interface ResultDisplayProps {
  outputFilename: string;
  outputUrl: string;
  durationSeconds: number;
  modelUsed: string;
  originalWidth: number;
  originalHeight: number;
  outputWidth: number;
  outputHeight: number;
  message?: string;
}

export default function ResultDisplay({
  outputFilename,
  outputUrl,
  durationSeconds,
  modelUsed,
  originalWidth,
  originalHeight,
  outputWidth,
  outputHeight,
  message,
}: ResultDisplayProps) {
  const fullUrl = getResultUrl(outputFilename);

  return (
    <div className="space-y-3">
      {message && (
        <p className="text-sm text-green-700 bg-green-50 rounded-lg p-2">{message}</p>
      )}
      <div className="overflow-hidden rounded-xl border border-charcoal-200 bg-white">
        <img
          src={fullUrl}
          alt="Result"
          className="mx-auto max-h-[400px] object-contain"
          loading="lazy"
        />
      </div>
      <div className="flex flex-wrap items-center gap-4 rounded-xl border border-charcoal-200 bg-white p-4 text-sm">
        <div className="flex items-center gap-2 text-charcoal-600">
          <ImageIcon size={16} />
          <span>{outputWidth} × {outputHeight}px</span>
          {outputWidth !== originalWidth && (
            <span className="text-charcoal-400">(from {originalWidth} × {originalHeight}px)</span>
          )}
        </div>
        <div className="flex items-center gap-2 text-charcoal-600">
          <Clock size={16} />
          <span>{durationSeconds.toFixed(2)}s</span>
        </div>
        <div className="flex items-center gap-2 text-charcoal-600">
          <Cpu size={16} />
          <span className="font-mono text-xs">{modelUsed}</span>
        </div>
        <a
          href={fullUrl}
          download={outputFilename}
          className="ml-auto flex items-center gap-2 rounded-lg bg-charcoal-800 px-4 py-2 text-sm font-medium text-white hover:bg-charcoal-700"
        >
          <Download size={16} />
          Download
        </a>
      </div>
    </div>
  );
}
