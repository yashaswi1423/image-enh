import { useRef, useState, useCallback } from 'react';
import { Upload, FileImage, AlertCircle } from 'lucide-react';
import { uploadImage, UploadResponse, getErrorMessage } from '../services/api';

interface ImageUploaderProps {
  onUploaded: (response: UploadResponse) => void;
}

export default function ImageUploader({ onUploaded }: ImageUploaderProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [uploadInfo, setUploadInfo] = useState<UploadResponse | null>(null);

  const handleFile = useCallback(async (file: File) => {
    setError(null);
    setLoading(true);
    setPreview(null);
    setUploadInfo(null);

    // Client-side validation
    const allowed = ['image/jpeg', 'image/png', 'image/webp'];
    // Some browsers report an empty type (e.g. .webp on Windows): fall back to the extension
    const ext = file.name.split('.').pop()?.toLowerCase() ?? '';
    const okByExt = ['jpg', 'jpeg', 'png', 'webp'].includes(ext);
    if (!(allowed.includes(file.type) || (!file.type && okByExt))) {
      setError('Unsupported file format. Please upload JPG, PNG, or WEBP.');
      setLoading(false);
      return;
    }
    if (file.size > 20 * 1024 * 1024) {
      setError('File too large. Maximum size is 20 MB.');
      setLoading(false);
      return;
    }

    // Preview
    const reader = new FileReader();
    reader.onload = (e) => setPreview(e.target?.result as string);
    reader.readAsDataURL(file);

    try {
      const response = await uploadImage(file);
      setUploadInfo(response);
      onUploaded(response);
    } catch (err) {
      setError(getErrorMessage(err, 'Upload failed. Please try again.'));
    } finally {
      setLoading(false);
    }
  }, [onUploaded]);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  }, [handleFile]);

  return (
    <div className="space-y-4">
      <div
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
        onClick={() => inputRef.current?.click()}
        className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-12 transition-colors ${
          dragging ? 'border-charcoal-600 bg-charcoal-100' : 'border-charcoal-300 hover:border-charcoal-400 hover:bg-charcoal-50'
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/jpeg,image/png,image/webp"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            // Reset so choosing the same file again still triggers onChange
            e.target.value = '';
            if (file) handleFile(file);
          }}
        />
        {loading ? (
          <div className="flex flex-col items-center gap-3">
            <div className="spinner" />
            <p className="text-sm text-charcoal-500">Uploading...</p>
          </div>
        ) : (
          <div className="flex flex-col items-center gap-3">
            <div className="flex h-16 w-16 items-center justify-center rounded-full bg-charcoal-100">
              <Upload size={28} className="text-charcoal-500" />
            </div>
            <div className="text-center">
              <p className="text-sm font-medium text-charcoal-700">Drag & drop or click to upload</p>
              <p className="text-xs text-charcoal-500">JPG, PNG, WEBP - max 20MB</p>
            </div>
          </div>
        )}
      </div>

      {error && (
        <div className="flex items-start gap-2 rounded-lg bg-red-50 p-3 text-sm text-red-700">
          <AlertCircle size={16} className="mt-0.5 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {preview && uploadInfo && (
        <div className="rounded-xl border border-charcoal-200 bg-white p-4">
          <div className="flex items-center gap-2 text-sm font-medium text-charcoal-700">
            <FileImage size={16} />
            Uploaded Image
          </div>
          <div className="mt-3 flex gap-4">
            <img
              src={preview}
              alt="Preview"
              className="h-32 w-32 rounded-lg border border-charcoal-200 object-cover"
            />
            <div className="flex flex-col justify-center text-sm text-charcoal-600">
              <p><span className="font-medium">File:</span> {uploadInfo.filename}</p>
              <p><span className="font-medium">Dimensions:</span> {uploadInfo.width} × {uploadInfo.height}px</p>
              <p><span className="font-medium">Size:</span> {(uploadInfo.size_bytes / 1024).toFixed(1)} KB</p>
              <p><span className="font-medium">ID:</span> <code className="text-xs">{uploadInfo.safe_filename}</code></p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
