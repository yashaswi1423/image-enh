import { useState } from 'react';
import { Settings as SettingsIcon, Server, Cpu, HardDrive } from 'lucide-react';
import { getHealth, HealthResponse } from '../services/api';

export default function Settings() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [checking, setChecking] = useState(false);

  const checkHealth = async () => {
    setChecking(true);
    try {
      const h = await getHealth();
      setHealth(h);
    } catch {
      setHealth(null);
    } finally {
      setChecking(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-charcoal-800">Settings</h1>
        <p className="text-sm text-charcoal-500">System configuration and backend status.</p>
      </div>

      {/* Backend connection */}
      <div className="rounded-xl border border-charcoal-200 bg-white p-6">
        <div className="flex items-center gap-2 mb-4">
          <Server size={18} className="text-charcoal-600" />
          <h2 className="font-medium text-charcoal-800">Backend Connection</h2>
        </div>
        <div className="flex items-center gap-4">
          <button
            onClick={checkHealth}
            disabled={checking}
            className="rounded-lg border border-charcoal-300 px-4 py-2 text-sm font-medium text-charcoal-700 hover:bg-charcoal-50 disabled:opacity-50"
          >
            {checking ? 'Checking...' : 'Check Backend Status'}
          </button>
          {health && (
            <div className="flex items-center gap-2 text-sm">
              <span className={`h-2.5 w-2.5 rounded-full ${health.status === 'healthy' ? 'bg-green-500' : 'bg-red-500'}`} />
              <span className="text-charcoal-700">{health.status}</span>
              <span className="text-charcoal-400">v{health.version}</span>
            </div>
          )}
        </div>
      </div>

      {/* Device info */}
      <div className="rounded-xl border border-charcoal-200 bg-white p-6">
        <div className="flex items-center gap-2 mb-4">
          <Cpu size={18} className="text-charcoal-600" />
          <h2 className="font-medium text-charcoal-800">Compute Device</h2>
        </div>
        <div className="space-y-2 text-sm">
          {health ? (
            <>
              <p className="text-charcoal-700">Active device: <span className="font-mono">{health.device}</span></p>
              <p className="text-charcoal-700">CUDA available: <span className={health.cuda_available ? 'text-green-600' : 'text-charcoal-500'}>{health.cuda_available ? 'Yes' : 'No'}</span></p>
            </>
          ) : (
            <p className="text-charcoal-400">Click "Check Backend Status" to view device information.</p>
          )}
        </div>
      </div>

      {/* Configuration reference */}
      <div className="rounded-xl border border-charcoal-200 bg-white p-6">
        <div className="flex items-center gap-2 mb-4">
          <SettingsIcon size={18} className="text-charcoal-600" />
          <h2 className="font-medium text-charcoal-800">Configuration (Backend .env)</h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-charcoal-100 text-left text-xs text-charcoal-500">
                <th className="py-2 pr-4">Setting</th>
                <th className="py-2 pr-4">Default</th>
                <th className="py-2">Description</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-charcoal-50">
              {[
                ['SD_ENABLE', 'False', 'Enable Stable Diffusion (requires significant memory)'],
                ['DEVICE', 'auto', 'Compute device: auto, cpu, or cuda'],
                ['SWINIR_TASK', 'real_sr', 'Default SwinIR task'],
                ['SWINIR_SCALE', '4', 'Default super-resolution scale'],
                ['SWINIR_TILE_SIZE', '256', 'Tile size for large image inference'],
                ['SWINIR_AUTO_MAX_PIXELS', '40000', 'Auto mode on CPU: SwinIR up to this size, Real-ESRGAN above'],
                ['MODEL_CHECKPOINT_DIR', '../models/checkpoints', 'Folder with SwinIR / Real-ESRGAN / U2Net weights'],
                ['UNET_THRESHOLD', '0.5', 'Default segmentation threshold'],
                ['SD_NUM_INFERENCE_STEPS', '6', 'Default SD diffusion steps (LCM fast mode)'],
                ['SD_USE_LCM', 'True', 'Few-step LCM-LoRA sampling (much faster on CPU)'],
                ['SD_CACHE_DIR', '(HF default)', 'Where the ~4 GB Stable Diffusion model is downloaded'],
                ['SD_GUIDANCE_SCALE', '1.5', 'Default SD guidance scale'],
                ['MAX_UPLOAD_SIZE_MB', '20', 'Maximum upload file size'],
              ].map(([key, def, desc]) => (
                <tr key={key}>
                  <td className="py-2 pr-4 font-mono text-xs text-charcoal-700">{key}</td>
                  <td className="py-2 pr-4 font-mono text-xs text-charcoal-500">{def}</td>
                  <td className="py-2 text-charcoal-600">{desc}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Storage info */}
      <div className="rounded-xl border border-charcoal-200 bg-white p-6">
        <div className="flex items-center gap-2 mb-4">
          <HardDrive size={18} className="text-charcoal-600" />
          <h2 className="font-medium text-charcoal-800">Storage</h2>
        </div>
        <div className="space-y-1 text-sm text-charcoal-600">
          <p>Uploaded images: <code className="text-xs">storage/uploads/</code></p>
          <p>Processed outputs: <code className="text-xs">storage/outputs/</code></p>
          <p>Temporary files: <code className="text-xs">storage/temporary/</code></p>
          <p>Model checkpoints: <code className="text-xs">models/checkpoints/</code></p>
          <p>Database: <code className="text-xs">backend/image_enhancement.db</code> (SQLite)</p>
        </div>
      </div>
    </div>
  );
}
