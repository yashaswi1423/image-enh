import { useRef, useState, useEffect, useCallback } from 'react';

interface ComparisonSliderProps {
  beforeImage: string;
  afterImage: string;
  beforeLabel?: string;
  afterLabel?: string;
}

export default function ComparisonSlider({
  beforeImage,
  afterImage,
  beforeLabel = 'Before',
  afterLabel = 'After',
}: ComparisonSliderProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [position, setPosition] = useState(50); // percentage 0-100
  const dragging = useRef(false);

  const updatePosition = useCallback((clientX: number) => {
    if (!containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
    setPosition(pct);
  }, []);

  useEffect(() => {
    const onMove = (e: MouseEvent) => { if (dragging.current) updatePosition(e.clientX); };
    const onUp   = () => { dragging.current = false; };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => { window.removeEventListener('mousemove', onMove); window.removeEventListener('mouseup', onUp); };
  }, [updatePosition]);

  return (
    <div className="flex justify-center rounded-xl bg-charcoal-100">
    <div
      ref={containerRef}
      className="select-none relative inline-block overflow-hidden rounded-xl"
      style={{ cursor: 'ew-resize', touchAction: 'none' }}
      onMouseDown={(e) => { dragging.current = true; updatePosition(e.clientX); }}
      onTouchStart={(e) => updatePosition(e.touches[0].clientX)}
      onTouchMove={(e) => { e.preventDefault(); updatePosition(e.touches[0].clientX); }}
    >
      {/* ── After image (right side) — full size, always behind ── */}
      <img
        src={afterImage}
        alt={afterLabel}
        className="block h-auto max-h-[70vh] w-auto max-w-full"
        draggable={false}
      />

      {/* ── Before image (left side) — same size, clipped by clip-path ── */}
      <img
        src={beforeImage}
        alt={beforeLabel}
        draggable={false}
        className="absolute inset-0 h-full w-full object-fill"
        style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}
      />

      {/* ── Divider line ── */}
      <div
        className="absolute top-0 bottom-0 w-0.5 bg-white shadow-lg z-10 pointer-events-none"
        style={{ left: `${position}%`, transform: 'translateX(-50%)' }}
      />

      {/* ── Handle circle ── */}
      <div
        className="absolute top-1/2 z-10 flex h-9 w-9 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border-2 border-white bg-charcoal-800 shadow-lg pointer-events-none"
        style={{ left: `${position}%` }}
      >
        {/* left/right arrows */}
        <svg width="16" height="16" viewBox="0 0 16 16" fill="white">
          <path d="M5 8L2 5v6l3-3zM11 8l3-3v6l-3-3z" />
        </svg>
      </div>

      {/* ── Labels ── */}
      <div className="absolute left-3 top-3 z-20 rounded bg-black/60 px-2 py-1 text-xs font-semibold text-white pointer-events-none">
        {beforeLabel}
      </div>
      <div className="absolute right-3 top-3 z-20 rounded bg-black/60 px-2 py-1 text-xs font-semibold text-white pointer-events-none">
        {afterLabel}
      </div>
    </div>
    </div>
  );
}
