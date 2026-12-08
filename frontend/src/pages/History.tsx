import { useEffect, useState } from 'react';
import { History as HistoryIcon, Trash2, Download, Clock } from 'lucide-react';
import { getHistory, deleteHistory, getResultUrl, HistoryItem } from '../services/api';

export default function HistoryPage() {
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [loading, setLoading] = useState(true);

  const load = async () => {
    setLoading(true);
    try {
      const data = await getHistory(0, 100);
      setItems(data.items);
    } catch {
      // ignore
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { load(); }, []);

  const handleDelete = async (id: number) => {
    try {
      await deleteHistory(id);
      setItems((prev) => prev.filter((i) => i.id !== id));
    } catch {
      // ignore
    }
  };

  const formatDate = (ts: string | null) => {
    if (!ts) return '-';
    try {
      const d = new Date(ts);
      return d.toLocaleString();
    } catch {
      return ts;
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-charcoal-800">Processing History</h1>
        <p className="text-sm text-charcoal-500">View, download, and manage all image processing records.</p>
      </div>

      <div className="rounded-xl border border-charcoal-200 bg-white">
        {loading ? (
          <div className="flex items-center justify-center p-8">
            <div className="spinner" />
          </div>
        ) : items.length === 0 ? (
          <div className="p-12 text-center">
            <HistoryIcon size={32} className="mx-auto text-charcoal-300" />
            <p className="mt-2 text-sm text-charcoal-400">No processing history yet.</p>
          </div>
        ) : (
          <div className="divide-y divide-charcoal-100">
            {items.map((item) => (
              <div key={item.id} className="flex items-start gap-4 p-4">
                <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-charcoal-100">
                  <Clock size={16} className="text-charcoal-500" />
                </div>
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2">
                    <p className="text-sm font-medium text-charcoal-800">{item.operation}</p>
                    <span className={`rounded-full px-2 py-0.5 text-xs ${
                      item.status === 'completed' ? 'bg-green-100 text-green-700' : 'bg-red-100 text-red-700'
                    }`}>
                      {item.status}
                    </span>
                  </div>
                  <p className="mt-0.5 truncate text-xs text-charcoal-400">{item.original_filename}</p>
                  <div className="mt-1 flex flex-wrap gap-3 text-xs text-charcoal-500">
                    <span>{formatDate(item.upload_timestamp)}</span>
                    {item.model_used && <span>Model: {item.model_used}</span>}
                    {item.duration_seconds != null && <span>{item.duration_seconds.toFixed(2)}s</span>}
                    {item.original_width && <span>{item.original_width}x{item.original_height}px</span>}
                  </div>
                </div>
                <div className="flex shrink-0 items-center gap-2">
                  {item.output_filename && (
                    <a
                      href={getResultUrl(item.output_filename)}
                      download={item.output_filename}
                      className="rounded-lg border border-charcoal-200 p-2 text-charcoal-600 hover:bg-charcoal-100"
                      aria-label={`Download result for ${item.original_filename}`}
                    >
                      <Download size={14} />
                    </a>
                  )}
                  <button
                    onClick={() => handleDelete(item.id)}
                    className="rounded-lg border border-charcoal-200 p-2 text-red-500 hover:bg-red-50"
                    aria-label={`Delete record for ${item.original_filename}`}
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
