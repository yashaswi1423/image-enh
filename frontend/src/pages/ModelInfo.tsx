import { useEffect, useState } from 'react';
import { Cpu, CheckCircle2, XCircle } from 'lucide-react';
import { getModels, ModelsResponse, getErrorMessage } from '../services/api';

export default function ModelInfo() {
  const [data, setData] = useState<ModelsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getModels().then(setData).catch((e) => setError(getErrorMessage(e, 'Failed to load model info')));
  }, []);

  if (error) return <div className="rounded-lg bg-red-50 p-4 text-sm text-red-700">{error}</div>;

  if (!data) return <div className="flex justify-center p-8"><div className="spinner" /></div>;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-charcoal-800">Model Information</h1>
        <p className="text-sm text-charcoal-500">AI models integrated in the system and their current status.</p>
      </div>

      <div className="flex flex-wrap gap-4 text-sm">
        <div className="rounded-lg border border-charcoal-200 bg-white px-4 py-2">
          <span className="text-charcoal-500">Device:</span> <span className="font-medium text-charcoal-800">{data.device}</span>
        </div>
        <div className="rounded-lg border border-charcoal-200 bg-white px-4 py-2">
          <span className="text-charcoal-500">CUDA:</span> <span className="font-medium text-charcoal-800">{data.cuda_available ? 'Available' : 'Not Available'}</span>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        {data.models.map((model) => (
          <div key={model.name} className="rounded-xl border border-charcoal-200 bg-white p-5">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-charcoal-100">
                  <Cpu size={20} className="text-charcoal-600" />
                </div>
                <h2 className="font-medium text-charcoal-800">{model.name}</h2>
              </div>
              {model.loaded ? (
                <span className="flex items-center gap-1 text-xs text-green-600"><CheckCircle2 size={14} /> Loaded</span>
              ) : (
                <span className="flex items-center gap-1 text-xs text-charcoal-400"><XCircle size={14} /> Not Loaded</span>
              )}
            </div>
            <p className="mt-3 text-sm text-charcoal-500">{model.description}</p>
            <div className="mt-4 space-y-1 text-xs">
              <p><span className="text-charcoal-400">Task:</span> <span className="text-charcoal-700">{model.task}</span></p>
              <p><span className="text-charcoal-400">Device:</span> <span className="text-charcoal-700">{model.device}</span></p>
            </div>
          </div>
        ))}
      </div>

      <div className="rounded-xl border border-charcoal-200 bg-white p-6">
        <h2 className="font-medium text-charcoal-800">Architecture Details</h2>
        <div className="mt-3 space-y-3 text-sm text-charcoal-600">
          <div>
            <p className="font-medium text-charcoal-700">SwinIR (Swin Transformer for Image Restoration)</p>
            <p className="mt-1 text-xs text-charcoal-500">Developed by Liang et al. (2021). Uses shifted window-based self-attention for image restoration. Supports classical/real-world super-resolution, Gaussian denoising, and JPEG artifact removal. Each task requires a specific pretrained checkpoint.</p>
          </div>
          <div>
            <p className="font-medium text-charcoal-700">Real-ESRGAN (compact)</p>
            <p className="mt-1 text-xs text-charcoal-500">Wang et al. (2021). A small VGG-style network (SRVGGNetCompact, realesr-general-x4v3) trained on synthetic real-world degradations. Roughly 20× faster than SwinIR on CPU, so it handles large images and Full HD / 4K output.</p>
          </div>
          <div>
            <p className="font-medium text-charcoal-700">U-Net / U²-Net</p>
            <p className="mt-1 text-xs text-charcoal-500">Encoder-decoder with skip connections (Ronneberger et al., 2015). The app runs the pretrained U²-Net (Qin et al., 2020), a nested U-Net for salient-object segmentation, via ONNX Runtime; a GrabCut fallback is used if it is unavailable. scripts/train_unet.py trains a plain U-Net with Dice + BCE loss for experiments.</p>
          </div>
          <div>
            <p className="font-medium text-charcoal-700">Stable Diffusion</p>
            <p className="mt-1 text-xs text-charcoal-500">Latent diffusion for prompt-based background generation. Full mode: SD 1.5 inpainting with LCM-LoRA (4–8 steps). Light mode for CPUs with limited RAM: the compressed BK-SDM-Tiny model generates the scene. In both modes the original subject is composited back at full resolution using the segmentation matte.</p>
          </div>
        </div>
      </div>
    </div>
  );
}
