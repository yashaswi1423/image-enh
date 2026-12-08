import { useState } from 'react';
import { BarChart3, TrendingUp, Target, Gauge } from 'lucide-react';

export default function Evaluation() {
  const [tab, setTab] = useState<'enhancement' | 'segmentation' | 'editing'>('enhancement');

  const enhancementMetrics = [
    { name: 'PSNR', desc: 'Peak Signal-to-Noise Ratio (dB)', value: 'Measured against HR reference', note: 'Higher is better' },
    { name: 'SSIM', desc: 'Structural Similarity Index', value: 'Measured against HR reference', note: 'Range [0, 1], higher is better' },
    { name: 'MSE', desc: 'Mean Squared Error', value: 'Pixel-wise error', note: 'Lower is better' },
    { name: 'LPIPS', desc: 'Learned Perceptual Image Patch Similarity', value: 'When available', note: 'Lower is better' },
    { name: 'Time', desc: 'Processing time per image', value: 'Varies by hardware & image size', note: 'Seconds' },
  ];

  const segmentationMetrics = [
    { name: 'Dice Coefficient', desc: 'Overlap between prediction and ground truth', value: '2 * |A ∩ B| / (|A| + |B|)', note: 'Range [0, 1], higher is better' },
    { name: 'IoU', desc: 'Intersection over Union (Jaccard Index)', value: '|A ∩ B| / |A ∪ B|', note: 'Range [0, 1], higher is better' },
    { name: 'Precision', desc: 'True positives / predicted positives', value: 'TP / (TP + FP)', note: 'Higher is better' },
    { name: 'Recall', desc: 'True positives / actual positives', value: 'TP / (TP + FN)', note: 'Higher is better' },
    { name: 'F1-Score', desc: 'Harmonic mean of precision and recall', value: '2 * P * R / (P + R)', note: 'Higher is better' },
  ];

  const editingMetrics = [
    { name: 'Foreground Preservation', desc: 'How well the subject is preserved', value: 'Subjective / mask-based', note: 'Visual inspection + IoU with original mask' },
    { name: 'Mask Boundary Quality', desc: 'Smoothness of foreground-background transition', value: 'Subjective', note: 'Visual inspection' },
    { name: 'Background Consistency', desc: 'Coherence of generated background', value: 'Subjective', note: 'No artifacts or disjoint regions' },
    { name: 'Prompt Adherence', desc: 'How well the output matches the prompt', value: 'Subjective', note: 'CLIP score when feasible' },
    { name: 'Visual Artifacts', desc: 'Presence of unnatural elements', value: 'Subjective', note: 'Lower is better' },
  ];

  const metrics = tab === 'enhancement' ? enhancementMetrics : tab === 'segmentation' ? segmentationMetrics : editingMetrics;
  const icon = tab === 'enhancement' ? TrendingUp : tab === 'segmentation' ? Target : Gauge;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-charcoal-800">Model Evaluation</h1>
        <p className="text-sm text-charcoal-500">Evaluation metrics used for each model and methodology.</p>
      </div>

      {/* Tabs */}
      <div className="flex gap-2">
        {[
          { key: 'enhancement' as const, label: 'Enhancement (SwinIR)' },
          { key: 'segmentation' as const, label: 'Segmentation (U-Net)' },
          { key: 'editing' as const, label: 'Background Editing (SD)' },
        ].map((t) => (
          <button
            key={t.key}
            onClick={() => setTab(t.key)}
            className={`rounded-lg px-4 py-2 text-sm font-medium transition-colors ${
              tab === t.key ? 'bg-charcoal-800 text-white' : 'border border-charcoal-200 text-charcoal-600 hover:bg-charcoal-100'
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {/* Metrics table */}
      <div className="rounded-xl border border-charcoal-200 bg-white">
        <div className="flex items-center gap-2 border-b border-charcoal-100 p-4">
          <BarChart3 size={18} className="text-charcoal-600" />
          <h2 className="font-medium text-charcoal-800">Evaluation Metrics</h2>
        </div>
        <div className="divide-y divide-charcoal-100">
          {metrics.map((metric) => {
            const Icon = icon;
            return (
              <div key={metric.name} className="flex items-start gap-4 p-4">
                <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-charcoal-100">
                  <Icon size={14} className="text-charcoal-500" />
                </div>
                <div className="flex-1">
                  <p className="text-sm font-medium text-charcoal-800">{metric.name}</p>
                  <p className="text-xs text-charcoal-500">{metric.desc}</p>
                </div>
                <div className="text-right">
                  <p className="text-xs text-charcoal-600">{metric.value}</p>
                  <p className="text-xs text-charcoal-400">{metric.note}</p>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Methodology note */}
      <div className="rounded-xl border border-charcoal-200 bg-white p-6">
        <h2 className="font-medium text-charcoal-800">Methodology</h2>
        <div className="mt-3 space-y-2 text-sm text-charcoal-600">
          {tab === 'enhancement' && (
            <>
              <p>• SwinIR is evaluated using paired LR/HR test images from datasets like DIV2K or Set5/Set14.</p>
              <p>• PSNR and SSIM are computed between the super-resolved output and the ground-truth HR image.</p>
              <p>• Each task (SR, denoise, JPEG) requires its own checkpoint and appropriate test data.</p>
              <p>• Processing time and memory are recorded for each image and hardware configuration.</p>
              <p>• Run <code className="text-xs bg-charcoal-100 px-1 rounded">python scripts/evaluate_models.py</code> to generate the report.</p>
            </>
          )}
          {tab === 'segmentation' && (
            <>
              <p>• U-Net is evaluated on a held-out test set with ground-truth binary masks.</p>
              <p>• Dice coefficient and IoU measure overlap quality between predicted and true masks.</p>
              <p>• Precision, recall, and F1 provide additional insight into segmentation accuracy.</p>
              <p>• A trained checkpoint is required for meaningful results; random weights produce invalid metrics.</p>
              <p>• Run <code className="text-xs bg-charcoal-100 px-1 rounded">python scripts/evaluate_models.py</code> after training.</p>
            </>
          )}
          {tab === 'editing' && (
            <>
              <p>• Stable Diffusion background editing is inherently subjective — no ground-truth reference exists for generated backgrounds.</p>
              <p>• Foreground preservation can be measured by comparing the original and output foreground masks (IoU).</p>
              <p>• Background consistency and prompt adherence are evaluated through visual inspection.</p>
              <p>• CLIP score can be computed when feasible to measure prompt-image alignment.</p>
              <p>• Results are reported as qualitative assessments, not fabricated quantitative metrics.</p>
            </>
          )}
        </div>
      </div>

      <div className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-800">
        <p className="font-medium">Important Note</p>
        <p className="mt-1">Quantitative metrics are only displayed when actual ground-truth reference data exists and the evaluation has been run. For unpaired real-world images, results are clearly distinguished as subjective visual comparisons. No metrics are fabricated.</p>
      </div>
    </div>
  );
}
