import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Wand2, Scissors, ImagePlus, Workflow, History, Cpu, ArrowRight } from 'lucide-react';
import { getHealth, getHistory, HealthResponse, HistoryListResponse } from '../services/api';

export default function Dashboard() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [history, setHistory] = useState<HistoryListResponse | null>(null);

  useEffect(() => {
    getHealth().then(setHealth).catch(() => {});
    getHistory(0, 5).then(setHistory).catch(() => {});
  }, []);

  const stats = [
    { label: 'Total Operations', value: history?.total ?? 0 },
    { label: 'Device', value: health?.device ?? '...' },
    { label: 'CUDA', value: health?.cuda_available ? 'Available' : 'Not Available' },
    { label: 'Version', value: health?.version ?? '...' },
  ];

  const tools = [
    { to: '/enhancement', icon: Wand2, title: 'Image Enhancement', desc: 'Super-resolution, denoising & restoration with SwinIR' },
    { to: '/background-removal', icon: Scissors, title: 'Background Removal', desc: 'Foreground segmentation & transparent PNG with U-Net' },
    { to: '/background-editor', icon: ImagePlus, title: 'AI Background Editor', desc: 'Prompt-based background generation with Stable Diffusion' },
    { to: '/workflow', icon: Workflow, title: 'Complete Workflow', desc: 'End-to-end pipeline: enhance, segment & edit' },
  ];

  return (
    <div className="space-y-8">
      {/* Hero */}
      <div className="rounded-2xl border border-charcoal-200 bg-white p-8">
        <h1 className="text-2xl font-bold text-charcoal-800">Image Enhancement Using Deep Learning Models</h1>
        <p className="mt-2 text-charcoal-500">
          An AI-powered platform combining SwinIR, U-Net, and Stable Diffusion for image restoration,
          segmentation, and prompt-based editing.
        </p>
        <div className="mt-4 flex gap-3">
          <Link
            to="/enhancement"
            className="flex items-center gap-2 rounded-lg bg-charcoal-800 px-4 py-2 text-sm font-medium text-white hover:bg-charcoal-700"
          >
            Get Started <ArrowRight size={16} />
          </Link>
          <Link
            to="/models"
            className="flex items-center gap-2 rounded-lg border border-charcoal-300 px-4 py-2 text-sm font-medium text-charcoal-700 hover:bg-charcoal-50"
          >
            <Cpu size={16} /> Model Info
          </Link>
        </div>
      </div>

      {/* Stats */}
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        {stats.map((stat) => (
          <div key={stat.label} className="rounded-xl border border-charcoal-200 bg-white p-4">
            <p className="text-xs text-charcoal-500">{stat.label}</p>
            <p className="mt-1 text-lg font-semibold text-charcoal-800">{stat.value}</p>
          </div>
        ))}
      </div>

      {/* Tools */}
      <div>
        <h2 className="mb-4 text-lg font-semibold text-charcoal-800">Quick Access</h2>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {tools.map((tool) => {
            const Icon = tool.icon;
            return (
              <Link
                key={tool.to}
                to={tool.to}
                className="group flex items-start gap-4 rounded-xl border border-charcoal-200 bg-white p-5 transition-colors hover:border-charcoal-400 hover:bg-charcoal-50"
              >
                <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-lg bg-charcoal-100 text-charcoal-600">
                  <Icon size={24} />
                </div>
                <div>
                  <p className="font-medium text-charcoal-800">{tool.title}</p>
                  <p className="mt-1 text-sm text-charcoal-500">{tool.desc}</p>
                </div>
                <ArrowRight size={18} className="ml-auto self-center text-charcoal-300 group-hover:text-charcoal-600" />
              </Link>
            );
          })}
        </div>
      </div>

      {/* Recent history */}
      <div>
        <div className="flex items-center justify-between">
          <h2 className="mb-4 text-lg font-semibold text-charcoal-800">Recent Activity</h2>
          <Link to="/history" className="text-sm text-charcoal-500 hover:text-charcoal-700">View all</Link>
        </div>
        <div className="rounded-xl border border-charcoal-200 bg-white">
          {history && history.items.length > 0 ? (
            <div className="divide-y divide-charcoal-100">
              {history.items.map((item) => (
                <div key={item.id} className="flex items-center gap-4 p-4">
                  <History size={16} className="text-charcoal-400" />
                  <div className="flex-1">
                    <p className="text-sm font-medium text-charcoal-700">{item.operation}</p>
                    <p className="text-xs text-charcoal-400">{item.original_filename}</p>
                  </div>
                  <span className={`rounded-full px-2 py-0.5 text-xs ${
                    item.status === 'completed' ? 'bg-green-100 text-green-700' : 'bg-charcoal-100 text-charcoal-600'
                  }`}>
                    {item.status}
                  </span>
                </div>
              ))}
            </div>
          ) : (
            <div className="p-8 text-center text-sm text-charcoal-400">No processing history yet.</div>
          )}
        </div>
      </div>

      {/* Project info */}
      <div className="rounded-xl border border-charcoal-200 bg-white p-6">
        <h2 className="mb-3 text-lg font-semibold text-charcoal-800">Project Information</h2>
        <div className="grid grid-cols-1 gap-4 text-sm md:grid-cols-2">
          <div>
            <p className="text-charcoal-500">Project Code</p>
            <p className="font-medium text-charcoal-700">22CSE65 - Project Phase 1</p>
          </div>
          <div>
            <p className="text-charcoal-500">Institution</p>
            <p className="font-medium text-charcoal-700">New Horizon College of Engineering, Bengaluru</p>
          </div>
          <div>
            <p className="text-charcoal-500">Department</p>
            <p className="font-medium text-charcoal-700">Computer Science and Engineering</p>
          </div>
          <div>
            <p className="text-charcoal-500">Guide</p>
            <p className="font-medium text-charcoal-700">Mr. M. Vinayaka, Assistant Professor, CSE, NHCE</p>
          </div>
        </div>
        <div className="mt-4 border-t border-charcoal-100 pt-3">
          <p className="text-xs text-charcoal-500">Presented by:</p>
          <div className="mt-1 flex flex-wrap gap-4 text-sm text-charcoal-700">
            <span>P M Mohammed Rayyan - 1NH23CS177</span>
            <span>P Madhav - 1NH23CS178</span>
            <span>Preetham S - 1NH23CS192</span>
          </div>
        </div>
      </div>
    </div>
  );
}
